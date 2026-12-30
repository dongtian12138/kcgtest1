"""Separate an actual axis/translation error from uncertainty in the legacy
camera reference. Use only the six existing L exposures. Numerical pose
truth is accessed strictly after creating each estimate.
"""
from pathlib import Path
import os,sys,argparse,json,hashlib,inspect
import numpy as np
from 整程 import read,sha,base
def compare(model,trial,dest):
    sys.path[:0]=[str(model),str(model/'finish'),str(base)]
    from twin import inhand as local
    from twin.proof import encode,fk,read as cloud,frame
    from twin.arm import inv,H_B,flip
    from 接口几何 import Model
    folder=trial/'pickup';h=read(folder/'prefix.json');hist=h['observations'];z=Model.from_build(read(model/'model_provenance.json'))
    if not hist.get('hover_axis'):return
    common=hist['hover_axis']['common_mm']
    with np.load(folder/'coordinates.npz')as s:
        q=np.vstack([s[f'stage_{k}'][:,:31]for k in range(len(s.files))])
    signals=[];decoded=[];stamps=[]
    with np.load(folder/'depth.npz')as s:
        for u in h['frames']:
            nm=u['name']
            if not nm.startswith('hover'):continue
            time=u['time_s'];i=round(time*h['hz'])
            assert abs(time-q[i,0])<1.e-7
            z0,d,c=[s[nm+'_'+key]for key in ('z','rays','matrix')]
            c=c.copy();c[:3,3]+=common
            stamps.append(int(i))
            signals.append(cloud(z0,d,c,encode(q[i,1:22])))
    assert len(signals)==6
    p=np.concatenate(signals)
    # TE and J599 use different rigid lands between the ring and rear ferrule.
    start=(z.S['plug_length']-z.S['rear_land']-z.S['rear_thread_length'])if z.te else z.L['retainer_top']
    end=z.S['plug_length']-z.S['rear_land']
    high=end-.07;low=max(start+.50,high-3.8)
    crest=z.S['plug_length'];dielectric=30.31 if not z.te else 31.
    shift=.326+dielectric-crest
    adapted='optical_shell'in read(model/'model_provenance.json')
    assert 0.<high-low<=3.81
    def realize(profile,rim):
        text=inspect.getsource(local.face)+'\n'+inspect.getsource(local.refine_surface)
        txt=text
        if adapted:
            txt=txt.replace(f'(z>{low:.6f})&(z<{high:.6f})','(z>22.7)&(z<26.3)').replace(f'+({shift:.6f})*','+.326*')
        if profile:
            assert txt.count('(z>22.7)&(z<26.3)')==1
            txt=txt.replace('(z>22.7)&(z<26.3)',f'(z>{low:.6f})&(z<{high:.6f})')
        if rim:
            assert txt.count('+.326*')==1
            txt=txt.replace('+.326*',f'+({shift:.6f})*')
        namespace={'np':np}
        exec(compile(txt,'<registered-scene-geometry>','exec'),namespace)
        a=namespace['face'](p)
        b=namespace['refine_surface'](p,a)
        if b is None:return None
        axis=.5*(np.array(b['normal'])+a['normal']);axis/=np.linalg.norm(axis)
        point=.5*(np.array(b['point'])+a['point'])
        return dict(point=point,normal=axis,inner_plane=a,combined=b,profile=profile,rim=rim,algorithm=hashlib.sha256(txt.encode()).hexdigest())
    fit={key:realize(a,b)for key,a,b in [('reference',0,0),('height_only',0,1),('side_only',1,0),('both',1,1)]}
    for key in ('normal','point'):assert np.max(abs(fit['both'if adapted else'reference'][key]-hist['hover_axis'][key]))<1.e-8
    def actual(i):
        d=fk(q[i,1:]);g=inv(frame(d,'frozen_hand')@H_B@flip)@frame(d,'instrumented_tool')
        return g[:3,3],g[:3,2]
    a,n=actual(stamps[-1]);x,u=actual(len(q)-1)
    for rec in fit.values():
        if rec is None:continue
        for target,point,axis in [('camera',a,n),('end_pickup',x,u)]:
            error=rec['point']-point
            rec[target]=dict(xy_mm=np.linalg.norm(error[:2]),z_mm=error[2],angle_deg=np.degrees(np.arccos(np.clip(rec['normal']@axis,-1.,1.))))
    truth=dict(position=a,normal=n,during_images_drift_mm=max(np.linalg.norm(actual(i)[0]-a)for i in stamps))
    result=dict(trial=trial.name,model=z.variant,origin=sha(folder/'depth.npz'),points=len(p),control=sha(model/'twin/inhand.py'),
                source=sha(Path(__file__)),nominal_start_mm=start,nominal_end_mm=end,probe_band_mm=[low,high],metal_minus_dielectric_mm=crest-dielectric,
                hypotheses=fit,offline_reference=truth,primary_profile="both"if adapted else"reference",original_update=hist.get('updated'))
    dest.mkdir(exist_ok=True,parents=True)
    (dest/(trial.name+'.json')).write_text(json.dumps(result,indent=1,allow_nan=False,ensure_ascii=False,default=lambda a:a.tolist())+'\n')
    print(trial.name,'lateral, tilt at exposure',[(k,(round(v['camera']['xy_mm'],3),round(v['camera']['angle_deg'],3))if v else None)for k,v in fit.items()],flush=True)
if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('model',type=Path);p.add_argument('trials',nargs='+',type=Path)
    p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    for t in a.trials:compare(a.model.resolve(),t.resolve(),a.out)
