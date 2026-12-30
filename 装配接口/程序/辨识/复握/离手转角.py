"""Decompose the robot's held rotation, checking the reported pre-step poses
against synchronized dense kinematics. The socket stays at its registered pose.
Positive angles correspond to tightening. Movement is not a pass condition.
"""
from pathlib import Path
import sys,math,csv,json,subprocess,hashlib
import numpy as np,pandas as pd,mujoco as mj
from scipy.spatial.transform import Rotation
here=Path(__file__).resolve().parent
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(f):return json.loads(f.read_text())
def motion(e,ev,tag):
    t=e/'整程'/tag;d=e/'延长'/tag;f=ev/'离手保持'/(tag+'.json')
    u=read(f);src=d/'trace.csv.poses'
    if src.is_file():buf=src.read_bytes()
    else:buf=subprocess.check_output(['zstd','-dcq',str(src)+'.zst'])
    assert hashlib.sha256(buf).hexdigest()==u['streams']['trace.csv.poses']['full']
    raw=np.frombuffer(buf,dtype='<f8').reshape(-1,31)
    n=60*7680;assert n==u['rows']
    q=raw[-n-1:,1:];ts=raw[-n-1:,0]
    assert np.max(abs(np.diff(ts)-1/7680))<1e-9
    m=mj.MjModel.from_binary_path(str(t/'start/live.mjb'));s=mj.MjData(m)
    with np.load(t/'start/carry.npz')as state:mj.mj_setState(m,s,state['live'],mj.mjtState.mjSTATE_INTEGRATION)
    mj.mj_kinematics(m,s)
    so=s.body('socket');origin=so.xpos.copy();axis=so.xmat.copy().reshape(3,3)
    assert m.body_parentid[m.body('instrumented_tool').id]==0
    A=axis.T@Rotation.from_quat(q[:,[25,26,27,24]]).as_matrix()
    body=-np.unwrap(np.arctan2(-A[:,0,1],A[:,0,0]))
    relative=q[:,29];ring=body+relative
    depth=-(q[:,21:24]-origin)@axis[:,2];ring_depth=depth+q[:,28]*A[:,2,2]
    samples=pd.read_csv(d/'trace.csv',usecols='t item_z item_angle nut_z nut_angle spin guide_normal'.split())
    samples=samples[samples.t>ts[0]+.5/7680]
    ii=np.rint((samples.t.to_numpy()-ts[0])*7680.).astype(int)
    assert ii.min()>=1 and ii.max()<=n and np.max(abs(samples.t.to_numpy()-ts[ii]))<1e-6
    # Pose fields precede integration. The logged spin shares the step end.
    angle=lambda x:float(np.max(abs(np.angle(np.exp(1j*x)))))
    arcerr=max(angle(samples.item_angle.to_numpy()+body[ii-1]),
               angle(samples.nut_angle.to_numpy()-ring[ii-1]+math.pi),angle(samples.spin.to_numpy()-relative[ii]))
    axialerr=max(np.max(abs(samples.item_z.to_numpy()+depth[ii-1])),np.max(abs(samples.nut_z.to_numpy()+ring_depth[ii-1])))
    assert arcerr<1.e-7 and axialerr<1.e-6,(arcerr,axialerr)
    lines=[]
    for start,end in [(0,3),(3,60),(0,60)]:
        a=start*7680;b=end*7680;ix=slice(a,b+1)
        def diff(x):return float(x[b]-x[a])
        r=dict(start_s=start,end_s=end)
        for k,z in [('ring_socket_deg',ring),('body_socket_deg',body),('ring_body_deg',relative)]:
            r[k]=math.degrees(diff(z));r[k+'_range']=math.degrees(float(np.ptp(z[ix])))
        r.update(depth_um=1000*diff(depth),ring_depth_um=1000*diff(ring_depth),local_slide_um=1000*diff(q[:,28]))
        assert abs(r['ring_socket_deg']-r['body_socket_deg']-r['ring_body_deg'])<1e-8
        lines.append(r)
    result=dict(trial=tag,evidence=sha(f),code=sha(Path(__file__)),model=sha(t/'start/live.mjb'),stream=sha(d/'trace.csv'),
         samples=n,replayed_frames=len(ii),frame_yaw_error_rad=arcerr,frame_z_error_mm=axialerr,intervals=lines,
         sampled_guide_positive=int((samples.guide_normal>0.).sum()),sampled_guide_peak_N=float(samples.guide_normal.max()))
    out=ev/'离手转角';out.mkdir(exist_ok=True,parents=True)
    (out/f.name).write_text(json.dumps(result,indent=1,allow_nan=False)+'\n')
    print(e.name,tag,len(ii),result['sampled_guide_positive'],[round(v,8)for v in lines[-1].values()])
if __name__=='__main__':
    assert __debug__;motion(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
