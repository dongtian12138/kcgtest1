"""A contact-state unit test. Compare an uninterrupted block, block boundaries
and restoration from a MuJoCo integration state plus all 128 elastomer flags.
A deliberately cleared history is a sensitivity control, never a delivery trajectory."""
from pathlib import Path
import numpy as np,sys,os,tempfile,json,hashlib,argparse
from 连续台架 import D,motion,register,mj,sha,root,te
def run(tag,dest):
    for key in ('BENCH_KEEP_FREE','BENCH_MAX_CLOSING_NM','J35_BEARING_LOG','B4_M2_TRACE'):os.environ.pop(key,None)
    folder,meta,m,d,func=register(tag,7680,False)
    asset=folder/'finish/socket.bin'
    # In the middle of the unloading envelope use an already reversed seal.
    # Position the screw in the middle of the flank gap; give the socket no drive.
    depth=14.708;pitch=D.h
    ref=D.start_angle()+2*np.pi+(depth-D.S['shoulder']-D.G.backlash/2)/pitch
    d.qpos[2]=-depth;d.qpos[-1]=ref
    assert D.G.signed(depth,ref)>0.
    flags=mj.mjtState.mjSTATE_INTEGRATION
    def save(x):
        y=np.zeros(mj.mj_stateSize(m,flags));mj.mj_getState(m,x,y,flags);return y
    start=save(d)
    def build():
        z=mj.MjData(m);mj.mj_setState(m,z,start,flags);return z
    line=np.tile([0.,0.,0.,3500.,ref,30.,.075],(26,1))
    unsplit,blocks,resume,clear=[build()for _ in range(4)]
    h=np.ones(128,np.uint8);w=h.copy();z=h.copy();f=h.copy()
    a=motion(asset,m,unsplit,func,line,len(line),history=h)
    b=motion(asset,m,blocks,func,line,7,history=w)
    with tempfile.TemporaryDirectory()as tmp:
        step=Path(tmp)
        c=motion(asset,m,resume,func,line,7,history=z,checkpoints=step)
        for p in sorted(step.glob('chunk_*.npz'))[2:]:p.unlink()
        z.fill(1);resume=build()
        r=motion(asset,m,resume,func,line,7,history=z,checkpoints=step)
    lost=np.zeros(128,np.uint8)
    ctrl=motion(asset,m,clear,func,line,len(line),history=lost)
    assert all(np.array_equal(a,q)for q in [b,c,r]) and np.array_equal(save(unsplit),save(resume)) and np.array_equal(h,z)and np.array_equal(h,w)
    assert np.all(a[:3,60]==128) and np.all(ctrl[:3,60]==0)
    record=dict(tag=tag,initial_mm=depth,initial_flags=128,steps=len(a),chunk_steps=7,interrupted_after_steps=14,fields=int(a.shape[1]),match_all_samples=True,match_final_state=True,match_history=True,
                seal_unload_first_N=a[0,50],seal_cleared_first_N=ctrl[0,50],max_delta_seal_N=max(abs(ctrl[:,50]-a[:,50])),
                trace_hash=hashlib.sha256(a.tobytes()).hexdigest(),source=sha(Path(__file__)))
    print(tag,record,flush=True)
    dest.mkdir(exist_ok=True,parents=True)
    (dest/(tag+'_连续性.json')).write_text(json.dumps(record,allow_nan=False,indent=2,default=float)+'\n')
if __name__=='__main__':
 if not __debug__:raise RuntimeError('requires assertions')
 p=argparse.ArgumentParser();p.add_argument('--dest',type=Path,required=True)
 args=p.parse_args()
 for tag in (['TE']if te else ['A','B','C']):run(tag,args.dest)
