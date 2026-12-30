"""Offline component comparison at the same two recorded proof exposures.
The exact body pose is used only to render a counterfactual depth image.
Each estimate (including the axis) still uses image and rounded encoders.
"""
from pathlib import Path
import argparse,os,sys,json
import numpy as np
from 整程 import read,sha

def test(L,b,t,out):
    sys.path[:0]=[str(b),str(b/'finish')]
    from twin.proof import read as cloud,encode,fk,shell,fit,o,Window,payload,blocks
    from twin.registration import register
    from twin.inhand import estimate
    d=t/'pickup';s=read(d/'prefix.json');y=s['observations'];case=read(t/'input.json')
    captures={u['name']:u['time_s']for u in s['frames']if u['name']in ('proof0','proof1')}
    if len(captures)!=2:return
    spec=case['scene']['condition'];no,*_= [v['camera']for v in read(L/'条件/协议.json')['inputs'].values()if v['tag']==spec]
    blocks[spec]=tuple(no)
    with np.load(d/'coordinates.npz',allow_pickle=False)as states:
        z=np.vstack([states[f'stage_{j}'][:,:31]for j in range(len(states.files))])
    frames=[];times=[];label=case['scene']['id'];models=[];summary=[]
    with np.load(d/'depth.npz',allow_pickle=False)as shots:
        for i,j in enumerate(('proof0','proof1')):
            step=int(round(s['hz']*captures[j]));assert abs(z[step,0]-captures[j])<1.e-7
            Q=z[step,1:31]
            angles=encode(Q);assert len(angles)==15
            t0=[shots[j+'_'+col]for col in ('z','rays','matrix')]+[angles]
            frames.append(t0)
            times.append(captures[j])
            view=Window(Q);depth=view.draw(payload(Q),False)
            da=view.capture(depth,label,i,spec)
            assert all(np.array_equal(a,b)for a,b in zip(t0[1:],da[1:]))
            # Same seed/calibration, all occluders except the wire unchanged.
            # A retained finite ray can only move back when the wires are removed.
            similar=np.isfinite(t0[0])&np.isfinite(da[0])
            assert similar.sum()>80
            delta=da[0][similar]-t0[0][similar];assert min(delta)>-1.e-6
            summary.append(dict(view=i,hits=int(np.isfinite(t0[0]).sum()),shared=int(similar.sum()),equal=int(np.sum(delta==0.)),
                    affected=int(np.sum(delta>0.)),hidden_elsewhere=int(np.sum(np.isfinite(t0[0])&~np.isfinite(da[0])))))
            # One common surface without cable; retain the dropped-pixel mask
            # and depth rays of the original to separate noise and calibration.
            missing=~np.isfinite(t0[0])
            noisefree=depth.copy();noisefree[missing]=np.inf
            omitted=(t0[0]!=da[0])&~missing
            masked=noisefree.copy();masked[omitted]=np.inf
            models.append(dict(recorded=t0,no_wire=da,no_depth_noise=[noisefree,*da[1:]],uncovered_pixels=[masked,*da[1:]],
                               nominal_calibration=view.capture(depth,label,i,'clean')))
    rows=[]
    for name in models[0]:
        actual=[a[name]for a in models]
        fs,delta=register(actual,fk,lambda tile,calib,arm:o.mask(tile,calib,o.hand_links(arm)))
        if name=='recorded':
            expected=y['proof_common_mm']
            if expected is not None:assert np.allclose(delta,expected,atol=1.e-7)
        axes=estimate(fs)[2]
        for i,f in enumerate(fs):
            p=cloud(*f);w=shell(p,True,local_check=False);axis=axes[i]
            rec=dict(view=i,configuration=name,status=w['status'],captured=times[i],back=w.get('back'),z=w.get('z'),
                     mad=w.get('mad'),original_limit=.45)
            if axis and 'mad'in w:
                r=np.linalg.norm(p[:,:2],axis=1)
                zone=(r>=16.)&(r<=20.8)&(p[:,2]>22.75)&(p[:,2]<26.25)
                center=fit(p[zone,:2],18.4);rr=np.linalg.norm(p[:,:2]-[center['x'],center['y']],axis=1)
                band=(rr>15.3)&(rr<17.5)&(p[:,2]>27.)&(p[:,2]<33.)
                n=np.array(axis['normal']);orig=p[band,2];tilt=p[band]@n
                def deviation(u):return float(np.median(abs(u-np.median(u))))
                assert abs(deviation(orig)-w['mad'])<1.e-10
                rec.update(angle_deg=float(np.degrees(np.arccos(np.clip(n[2],-1,1)))),
                      projected_mad=deviation(tilt),q05=float(np.quantile(orig,.05)),q95=float(np.quantile(orig,.95)))
            rows.append(rec)
    rec=dict(trial=t.name,source=sha(d/'depth.npz'),prefix=sha(d/'prefix.json'),script=sha(Path(__file__)),
             recorded_result=y['proof_optical'],images=summary,comparisons=rows,scope='fixed proof images only; do not rescore or feed the controller')
    out.mkdir(exist_ok=True,parents=True)
    (out/(t.name+'.json')).write_text(json.dumps(rec,indent=2,ensure_ascii=False,allow_nan=False,default=lambda a:a.tolist())+'\n')
    print(t.name,summary)
    for e in rows:print(e['configuration'],e['view'],e['status'],e.get('mad'),e.get('projected_mad'),e.get('angle_deg'))
if __name__=='__main__':
    if not __debug__:raise SystemExit('requires enabled assertions')
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('project','build','trial','out'):p.add_argument(name,type=Path)
    a=p.parse_args();test(a.project.resolve(),a.build.resolve(),a.trial.resolve(),a.out)
