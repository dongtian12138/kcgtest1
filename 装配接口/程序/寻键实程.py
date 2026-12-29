"""Post-run audit of B4 entry. The virtual gauge cannot trigger a controller transition.
The 0.5 s fixed command tail is excluded from the scored motion throughout.
"""
import sys,json,hashlib,argparse
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
import mujoco as mj
root=Path(__file__).resolve().parents[1]
def sha(f):
    with f.open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def read(f):return json.loads(f.read_text())
def check(run,label):
    folder=run/'start'
    h=read(folder/'start.json')
    log=h['log']
    assert log['id']=='assembly_1867' and h['job']['requested_arc']==180 and h['job']['shift']==20.
    n=int(log['ticks'])
    p=np.load(folder/'poses.npy',mmap_mode='r');hz=1920
    assert p.shape==(n+hz//2,25) and abs(p[-1,0]-p[0,0]-(len(p)-1)/hz)<1.e-6
    m=mj.MjModel.from_binary_path(str(folder/'live.mjb'));d=mj.MjData(m)
    with np.load(folder/'carry.npz')as u:mj.mj_setState(m,d,u['live'],mj.mjtState.mjSTATE_INTEGRATION)
    mj.mj_kinematics(m,d)
    s=d.body('socket');o=s.xpos.copy();M=s.xmat.reshape(3,3).copy()
    q=m.joint('payload').qposadr[0]+1
    # Authoritative pose convention from physics/robot.hpp::Pose::values.
    v=p[:n,q:q+7];local=(v[:,:3]-o)@M
    raw=np.empty(n)
    for a in range(0,n,50000):
        z=v[a:a+50000,3:];X=M.T@Rotation.from_quat(z[:,[1,2,3,0]]).as_matrix()
        raw[a:a+len(z)]=np.arctan2(-X[:,0,1],X[:,0,0])
    with np.load(folder/'tap.npz')as u:t=dict(zip(u['columns'],u['values'].T))
    ids=t['step'].astype(int)-1
    assert np.all(np.diff(ids)==8) and ids[-1]==n-1
    assert np.max(np.abs(local[ids]-np.c_[t['pose_x'],t['pose_y'],t['pose_z']]))<1.e-8
    assert np.max(np.abs(raw[ids]-t['pose_c']))<1.e-8
    err=np.abs(np.degrees(raw));yaw=np.degrees(np.unwrap(raw))
    speed=np.diff(yaw)*hz
    assert abs(np.degrees(raw[-1])-log['end_yaw'])<1.e-7 and abs(-local[:,2].min()-log['max_depth'])<1.e-8
    depth=4.1
    def query(i,virtual=False,centered=False):
        d.qpos[:]=p[i,1:]
        if virtual:d.qpos[q-1:q+2]+=M[:,2]*(-depth-local[i,2])
        if centered:
            d.qpos[q-1:q+2]=o-M[:,2]*depth
            r=M@Rotation.from_rotvec([0.,0.,raw[i]]).as_matrix()
            d.qpos[q+2:q+6]=Rotation.from_matrix(r).as_quat()[[3,0,1,2]]
        mj.mj_fwdPosition(m,d)
        hit={}
        for c in d.contact:
            a,b=[m.geom(int(k)).name for k in c.geom]
            if b.startswith('wall'):a,b=b,a
            if a.startswith('wall') and (b.startswith('key')or b=='pilot'):
                if c.dist < -1.e-6:hit[b]=max(hit.get(b,0.),float(-c.dist))
        return hit
    def state(i):
        return dict(step=int(i+1),elapsed_s=float((i+1)/hz),x_mm=float(local[i,0]),y_mm=float(local[i,1]),
                    yaw_deg=float(np.degrees(raw[i])),depth_mm=float(-local[i,2]),
                    actual_overlap_mm=query(i),gauge_overlap_mm=query(i,True),centered_gauge_overlap_mm=query(i,True,True))
    # Full-rate inspection near alignment. All other angles are outside the
    # measurement interval and are not used for the free-path count.
    near=np.flatnonzero(err<1.25)
    inside=[];cost=[];pilot=[];keys=[]
    for i in near:
        hit=query(i,True)
        if not hit:inside.append(i)
        pilot.append(hit.get('pilot',0.));keys.append(max((k for f,k in hit.items()if f.startswith('key')),default=0.))
        cost.append(max(hit.values(),default=0.))
    j=int(np.argmin(cost))
    def span(x):return [float(np.min(x)),float(np.max(x))]
    r=dict(model=label,case='1867_uniform_preset',status=read(run/'result.json')['outcome'],reason=log['reason'],
      pose_source={f:sha(folder/f)for f in ('live.mjb','carry.npz','poses.npy','tap.npz','start.json')},
      integration_hz=hz,active_samples=n,excluded_tail=len(p)-n,tap_verified=len(ids),
      nominal_arc_deg=2*h['job']['requested_arc'],nominal_shift_deg=h['job']['shift'],
      command_range_at_240Hz_deg=span(np.degrees(t['cmd_c'])),actual_range_unwrapped_deg=span(yaw),
      actual_angular_span_deg=float(np.ptp(yaw)),nearest_yaw=state(int(np.argmin(err))),last=state(n-1),
      deepest=state(int(np.argmin(local[:,2]))),max_abs_angular_rate_deg_s=float(abs(speed).max()),
      at_fastest=state(int(np.argmax(abs(speed)))+1),peak_lip_overlap_mm=log['max_overlap_mm'],
      gauge_depth_mm=depth,near_limit_deg=1.25,near_steps=len(near),free_steps=len(inside),
      near_min_key_overlap_mm=float(min(keys)),near_min_pilot_overlap_mm=float(min(pilot)),
      least_overlap_mm=float(cost[j]),least_overlap_state=state(near[j]),free_steps_at_depth_over_1p5=sum(int(-local[i,2]>1.5)for i in inside))
    if inside:r['first_free_gauge']=state(inside[0])
    print(label,n,'yaw',round(np.ptp(yaw),6),round(r['nearest_yaw']['yaw_deg'],6),
        'min',r['least_overlap_mm'],'free',len(inside),len(near),'max',round(r['max_abs_angular_rate_deg_s'],4),flush=True)
    return r
if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('M2',type=Path);a.add_argument('C',type=Path);a.add_argument('TE',type=Path)
    a.add_argument('--dest',type=Path,default=root/'验证/八例/寻键对照.json')
    a.add_argument('--both',type=Path)
    u=a.parse_args()
    records={key:check(getattr(u,key),key)for key in ('M2','C','TE')}
    if u.both:records['C_both']=check(u.both,'C_both')
    u.dest.parent.mkdir(exist_ok=True,parents=True)
    u.dest.write_text(json.dumps(records,indent=2,allow_nan=False)+'\n')
