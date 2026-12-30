"""Post-hoc probe of the mated geometry. No depth, yaw or simulation state is
fed into the controller. Compare at a frozen 6 mm diagnostic section only."""
from pathlib import Path
import argparse,os,json,hashlib
import numpy as np,mujoco as mj
from scipy.spatial.transform import Rotation
from 整程 import read,sha
def query(trial,dest):
    folder=trial/'start'
    if not (folder/'start.json').exists():return
    h=read(folder/'start.json');log=h['log'];n=int(log['ticks']);hz=1920
    p=np.load(folder/'poses.npy',mmap_mode='r')
    assert p.shape==(n+hz//2,31) and abs(p[-1,0]-p[0,0]-(len(p)-1)/hz)<1.e-6
    m=mj.MjModel.from_binary_path(str(folder/'live.mjb'));d=mj.MjData(m)
    with np.load(folder/'carry.npz')as u:mj.mj_setState(m,d,u['live'],mj.mjtState.mjSTATE_INTEGRATION)
    mj.mj_kinematics(m,d)
    s=d.body('socket');o=s.xpos.copy();M=s.xmat.reshape(3,3).copy()
    q=int(m.joint('payload').qposadr[0])+1;assert q==22
    v=p[:n,q:q+7];local=(v[:,:3]-o)@M
    raw=np.empty(n);tilt=raw.copy()
    for a in range(0,n,40000):
        z=v[a:a+40000,3:];X=M.T@Rotation.from_quat(z[:,[1,2,3,0]]).as_matrix()
        raw[a:a+len(z)]=np.arctan2(-X[:,0,1],X[:,0,0])
        tilt[a:a+len(z)]=np.degrees(np.arctan2(np.hypot(X[:,0,2],X[:,1,2]),X[:,2,2]))
    with np.load(folder/'tap.npz')as u:t=dict(zip(u['columns'],u['values'].T))
    ids=t['step'].astype(int)-1
    assert np.all(np.diff(ids)==8) and ids[-1]==n-1
    assert np.max(np.abs(local[ids]-np.c_[t['pose_x'],t['pose_y'],t['pose_z']]))<1.e-8
    assert np.max(np.abs(raw[ids]-t['pose_c']))<1.e-8
    err=np.abs(np.degrees(raw));yaw=np.degrees(np.unwrap(raw));speed=np.diff(yaw)*hz
    assert abs(np.degrees(raw[-1])-log['end_yaw'])<1.e-7 and abs(-local[:,2].min()-log['max_depth'])<1.e-8
    depth=float(h['job']['goal']);assert depth==6.
    def hit(i,move=False,ct=False,level=False,align=False):
        d.qpos[:]=p[i,1:]
        if move:d.qpos[q-1:q+2]+=M[:,2]*(-depth-local[i,2])
        if ct:d.qpos[q-1:q+2]=o-M[:,2]*depth
        if level or align:
            r=M@Rotation.from_rotvec([0.,0.,0. if align else raw[i]]).as_matrix()
            d.qpos[q+2:q+6]=Rotation.from_matrix(r).as_quat()[[3,0,1,2]]
        mj.mj_fwdPosition(m,d)
        clip={}
        for c in d.contact:
            a,b=[m.geom(int(k)).name for k in c.geom]
            if b.startswith('wall'):a,b=b,a
            if a.startswith('wall')and(b.startswith('key')or b=='pilot'):
                if c.dist < -1.e-6:clip[b]=max(clip.get(b,0.),float(-c.dist))
        return clip
    def pose(i):
        return dict(step=int(i+1),t_s=float(p[i,0]),x_mm=float(local[i,0]),y_mm=float(local[i,1]),
                offset_mm=float(np.linalg.norm(local[i,:2])),yaw_deg=float(np.degrees(raw[i])),tilt_deg=float(tilt[i]),
                depth_mm=float(-local[i,2]),actual=hit(i),at_6mm=hit(i,True),only_center=hit(i,True,True),
                only_parallel=hit(i,True,False,True),only_yaw_remaining=hit(i,True,True,True))
    closest=int(err.argmin());deep=int(local[:,2].argmin());assert not hit(closest,True,True,True,True)
    near=np.flatnonzero(err<1.25)
    # Use the same 240-Hz actuation samples as the real decision loop.
    examine=ids[err[ids]<1.25]
    if len(examine):
        peaks=np.array([max(hit(j,True).values(),default=0.)for j in examine]);best=int(examine[peaks.argmin()])
        empty=(peaks==0.)
        detail=dict(count=len(examine),clear=int(empty.sum()),least_overlap=pose(best),first_clear=pose(examine[empty][0])if empty.any()else None)
    else:detail=None
    o1=dict(trial=trial.name,status=read(trial/'result.json')['outcome'],reason=log['reason'],
        run=sha(trial/'result.json'),tap_sha=sha(folder/'tap.npz'),source=sha(folder/'poses.npy'),gauge_mm=depth,scored_as_success=False,
        samples=n,settle_excluded=len(p)-n,matched=len(ids),initial_yaw_deg=log.get('initial_yaw'),
        observed_sweep_deg=float(np.ptp(yaw)),actual_max_deg_s=float(abs(speed).max()),
        controller_request_deg_s=h['job']['speed'],near_degrees=1.25,near_steps=len(near),
        closest_to_axis_angle=pose(closest),deepest=pose(deep),last=pose(n-1),gauge=detail,exact_alignment_gauge_clear=True)
    print(trial.name,log['reason'],len(near),detail and detail['clear'],o1['closest_to_axis_angle'],flush=True)
    dest.mkdir(exist_ok=True,parents=True)
    (dest/(trial.name+'.json')).write_text(json.dumps(o1,ensure_ascii=False,allow_nan=False,indent=1,default=lambda v:v.item())+'\n')
if __name__=='__main__':
    if not __debug__:raise SystemExit('do not disable checks')
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('trials',nargs='+',type=Path);p.add_argument('--out',required=True,type=Path)
    u=p.parse_args()
    for t in u.trials:query(t.resolve(),u.out.resolve())
