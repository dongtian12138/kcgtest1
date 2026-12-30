"""Reproduce the two recorded L proof camera readings using only their original
depth, rays, calibration, recorded encoder sampling times and rounded encoders.
No object alignment or connector pose enters this calculation.
"""
from pathlib import Path
import numpy as np,sys,json,argparse,os
from 整程 import sha,read
def test(b,t,out):
    sys.path[:0]=[str(b),str(b/'finish')]
    from twin.proof import read as cloud,encode,fk,shell,o
    from twin.registration import register
    from twin.inhand import estimate
    d=t/'pickup';s=read(d/'prefix.json');y=s['observations']
    captures={u['name']:u['time_s']for u in s['frames'] if u['name']in ('proof0','proof1')}
    if len(captures)!=2:return
    # Compute angular readings at the exact instant of each acquisition.
    with np.load(d/'coordinates.npz',allow_pickle=False)as states:
        z=np.vstack([states[f'stage_{j}'][:,:22]for j in range(len(states.files))])
    frames=[];times=[]
    with np.load(d/'depth.npz',allow_pickle=False)as shots:
        for j in ('proof0','proof1'):
            step=int(round(s['hz']*captures[j]));assert abs(z[step,0]-captures[j])<1.e-7
            angles=encode(z[step,1:22]);assert len(angles)==15
            frames.append([shots[j+'_'+col]for col in ('z','rays','matrix')]+[angles])
            times.append(captures[j])
    frames,delta=register(frames,fk,lambda tile,calib,arm:o.mask(tile,calib,o.hand_links(arm)))
    old=y.get('proof_common_mm')
    if old is None:assert delta is None
    else:assert np.allclose(old,delta,rtol=0,atol=1.e-8)
    seen=estimate(frames)[2]
    data=[];converted='proof_surfaces'in y
    for i,f in enumerate(frames):
        x=cloud(*f)
        if converted:
            r=shell(x,True,local_check=False,axis=seen[i])
            ref=y['proof_surfaces'][i]
            assert r.keys()==ref.keys()
            for k,t0 in r.items():
                if isinstance(t0,str):assert t0==ref[k]
                else:assert abs(t0-ref[k])<1.e-8
        else:r=shell(x,True,local_check=False)
        r['t']=times[i];r['original_mad_limit_mm']=.45
        if y.get('measured_axis')and y['measured_axis'][i]is not None:
            assert seen[i] is not None
            assert np.allclose(seen[i]['point'],y['measured_axis'][i]['point'],rtol=0.,atol=1.e-7)
        data.append(r)
    code=next((f"{k}_{v['status']}"for k,v in zip(('A','B'),data)if v['status']!='SEEN'),None)
    if code:assert code==y['proof_optical'],(code,y['proof_optical'])
    doc=dict(role='recorded camera and quantized encoders',trial=t.name,status=s['status'],decision=y['proof_optical'],
        encoder_ok=y['proof_encoder'],measured_lift_mm=y['proof_hand'],camera_file=sha(d/'depth.npz'),procedure=sha(b/'twin/proof.py'),
        observations=data)
    out.mkdir(parents=True,exist_ok=True)
    (out/(t.name+'.json')).write_text(json.dumps(doc,ensure_ascii=False,allow_nan=False,indent=2,default=lambda a:a.tolist())+'\n')
    print(t.name,doc['decision'],[(e['status'],e.get('z'),e.get('mad'))for e in data])
if __name__=='__main__':
    if not __debug__:raise SystemExit('requires assertions')
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('model',type=Path);a.add_argument('trial',type=Path)
    a.add_argument('--out',type=Path,required=True);u=a.parse_args();test(u.model.resolve(),u.trial.resolve(),u.out)
