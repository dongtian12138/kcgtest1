"""Independent pose-increment reconstruction of the shoulder spring law.
Recover the axial projection from measured relative poses, with angular
velocity from the quaternion logarithm. No controller variables enter.
"""
from pathlib import Path
import sys,json,math,numpy as np,mujoco as mj
from scipy.spatial.transform import Rotation
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parent))
from 整程 import read,sha
def series(p,n,dtype='<f8'):return np.memmap(p,dtype,'r').reshape(-1,n)
def assess(trial,logs,full=False):
    stamp=trial/'start';m=mj.MjModel.from_binary_path(str(stamp/'live.mjb'));d=mj.MjData(m)
    assert sha(stamp/'live.mjb')==read(trial/'manifest.json')['start/live.mjb']
    with np.load(stamp/'carry.npz',allow_pickle=False)as s:mj.mj_setState(m,d,s['live'],mj.mjtState.mjSTATE_INTEGRATION)
    mj.mj_kinematics(m,d);seat=d.body('socket');axis=seat.xmat.reshape(3,3)[:,2].copy()
    start=trial/'finish' if full else logs
    names=[start/('m2_steps.f64'if full else 'thread.f64'),start/('trajectory.csv.poses'if full else 'trace.csv.poses'),
           logs/'2.f64',logs/'pressure.f64']
    metal,pose,digits,verify=[series(p,n)for p,n in zip(names,[18,31,22,12])]
    assert len(metal)==len(pose)==len(digits)==len(verify)
    N=23040;assert len(pose)>N
    n=metal[-N:];before=pose[-N-1:-1];after=pose[-N:];dt=1./7680.
    assert np.max(abs(after[:,0]-before[:,0]-dt))<1.e-8
    assert np.max(abs(after[:,0]-digits[-N:,0]))<1.e-8
    q=lambda a:Rotation.from_quat(a[:,[26,27,28,25]])
    x=q(before);y=q(after)
    w=(y*x.inv()).as_rotvec()/dt
    offset=before[:,22:25]-seat.xpos
    assert np.max(abs(offset@axis+n[:,16]))<1.e-7
    a=np.arange(32)*math.pi/16
    points=np.column_stack([19.335*np.cos(a),19.335*np.sin(a),np.full(32,15.0114)])
    gap=x.inv().apply(np.broadcast_to(axis,(N,3)))@points.T+(offset@axis)[:,None]
    vn=x.inv().apply(np.cross(axis,w))@points.T+(((after[:,22:25]-before[:,22:25])/dt)@axis)[:,None]
    K=1.5e8;C=.7*math.sqrt(K*m.body('instrumented_tool').mass[0]);margin=gap+dt*vn
    clean=np.where(gap<.02,np.maximum(0.,-K*margin-C*(vn+np.maximum(gap,0.)/dt))*.001/32.,0.)
    err=abs(np.sum(clean,axis=1)-n[:,10])
    timing=after[0,0]-dt
    cable=trial/'cable_hand.f64'if full else logs/'cable_hand.f64'
    contacts=np.fromfile(cable,'<f8').reshape(-1,40)
    fixture=trial/'digits.f32.fixture'if full else logs/'digits.f32.fixture'
    touches=np.fromfile(fixture,'<f8').reshape(-1,18)
    assert not full or (trial/'finish/carry.npz').exists()
    if full:
        with np.load(trial/'finish/carry.npz')as tail:peak=tail['wire'][79:81].copy()
        method='wire state, through final step'
    else:
        rod=series(logs/'loom.f64',240);peak=rod[-1,23:25].copy()
        method='cumulative through last logged cable frame'
    mass=float(m.body('instrumented_tool').mass[0]+m.body('ring').mass[0])
    gravity=abs(float(read(trial/'pickup/prefix.json')['request']['gravity']))
    dc=digits[-N:];info=dict(seconds=float(N*dt),samples=N,rate=7680,peak_error_N=float(err.max()),rms_error_N=float(np.sqrt(np.mean(err**2))),
        min_predicted_N=float(np.min(clean.sum(1))),max_predicted_N=float(np.max(clean.sum(1))),top_gap_mm=float(gap.max()),bottom_gap_mm=float(gap.min()),
        max_open_load_N=float(verify[-N:,3].max()),min_stop_N=float(n[:,10].min()),max_stop_N=float(n[:,10].max()),
        min_thread_N=float(n[:,9].min()),min_seal_N=float(n[:,14].min()),max_item_N=float(n[:,11].max()),max_jaw_N=float(n[:,12].max()),
        pin_range=[int(np.min(n[:,13])),int(np.max(n[:,13]))],finger_normal_N=dc[:,[16,10,4]].max(0).tolist(),
        flange_N=dc[:,[21,15,9]].max(0).tolist(),hand_cable_rows=int(np.sum(contacts[:,0]>=timing-1.e-7)),
        positive_flange_rows=int(np.sum((touches[:,1]>timing+1.e-7)&(touches[:,4]>0))),
        max_cable_force_N=float(peak[0]),max_cable_moment_Nm=float(peak[1]),method=method,gravity_m_s2=gravity,weight_N=gravity*mass,
        combined_upper_N=float(peak[0])+gravity*mass,source={p.name:sha(p)for p in names+[cable,fixture]},code=sha(Path(__file__)),full=full)
    info['observation']=bool(np.max(err)<.001 and min(info[k]for k in ['min_stop_N','min_thread_N','min_seal_N'])>0 and
        info['max_jaw_N']==info['max_item_N']==max(info['finger_normal_N'])==max(info['flange_N'])==0. and
        info['hand_cable_rows']==info['positive_flange_rows']==0 and info['min_stop_N']>info['combined_upper_N'])
    if full:info['unchanged_evaluation']=read(trial/'result.json')['outcome']
    return info
if __name__=='__main__':
    assert __debug__
    u,l,dst=map(Path,sys.argv[1:4]);out=assess(u,l,'--full'in sys.argv)
    dst.parent.mkdir(exist_ok=True,parents=True);dst.write_text(json.dumps(out,indent=1,ensure_ascii=False,allow_nan=False)+'\n')
    print(dst.name,*(out[k]for k in ['peak_error_N','bottom_gap_mm','min_stop_N','min_thread_N','max_cable_force_N','observation']))
