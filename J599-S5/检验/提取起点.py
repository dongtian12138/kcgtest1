"""Extract reproducible trial inputs from a completed main run or its
validated checkpoints. Run with a fresh directory when recomputing.
The archived starts in 验证 are directly usable without re-running the main trial.
"""
import argparse,hashlib
from pathlib import Path
import numpy as np
from 连续台架 import root,sha
def extract(k,tag,work,dest):
    idx=9 if tag=='pulse' else 16
    if tag=='pulse'and k!='A':raise ValueError(k)
    base=work/('.'+k+'_7680_中间状态')
    ps=[base/('chunk_%09d.npz'%(1920*i))for i in range(idx)]
    z=np.load(ps[-1],allow_pickle=False)
    a=np.vstack([np.load(f,allow_pickle=False)['trace']for f in ps]);r=a[-1]
    # Frozen 96 base channels and 12 new checks of strip/jaw contact work.
    assert a.shape==(idx*1920,108) and abs(r[0]-idx/4)<1.e-7
    assert not z['history'].any() and not a[:,60].any()
    assert min(a[:,6])>=0. and max(a[:,29])<1.e-5
    assert all(np.load(f,allow_pickle=False)['signature'].item()==z['signature'].item() for f in ps)
    main=work/f'{k}_7680.npz'
    if main.is_file():assert np.array_equal(a,np.load(main,allow_pickle=False)['trace'][:len(a)])
    q=sha(root/'装配'/k/'model_provenance.json')
    args=dict(state=z['state'],history=z['history'],model_sha=q,reference_signature=z['signature'],time_s=r[0],heading_rad=r[3],
              checkpoint_rows=len(a),trajectory_prefix_sha256=hashlib.sha256(a.tobytes()).hexdigest())
    if tag=='pulse':
        p=dest/'来向.npz';args['first_touch_rad']=a[np.flatnonzero(a[:,6]>0)[0],3]
    else:
        p=dest/(k+'_4秒.npz');args['peak_to_date']=max(a[:,5])
    dest.mkdir(exist_ok=True,parents=True);np.savez_compressed(p,**args)
    print(k,tag,r[0],sha(p))
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Use assertions')
    cli=argparse.ArgumentParser()
    cli.add_argument('case',choices=list('ABC'));cli.add_argument('stage',choices=['pulse','cap'])
    cli.add_argument('--work',type=Path,required=True);cli.add_argument('--dest',type=Path,required=True)
    p=cli.parse_args();extract(p.case,p.stage,p.work,p.dest)
