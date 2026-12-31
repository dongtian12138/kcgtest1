"""Unscored comparison of ring setback when fingers part. The body's
centre, ring-body axial play, ring axis angle, wrist angle and residual
spin are distinct signals. Controller inputs do not include contact truth."""
from 进度 import *
import mujoco as mj
from scipy.spatial.transform import Rotation
def capture(v,t,base=118,end=125,mode='stock',save=False):
    p,g,o=paths(v,t);f=p/'finish'
    m=mode=='stock'
    d=D/v/'试段'/mode/f'{t}_{base}_{end}'/'记录'
    file=f/'trajectory.csv'if m else d/'trace.csv'
    entries=lines(Path(str(file)+'.forces'))
    assert any(int(y['index'])==end for y in entries)
    n=sum(int(z['steps'])for z in entries if 0<=int(z['index'])<base)
    states=raw(Path(str(file)+'.poses'),31)
    b=raw((g if m else d)/'2.f64',22)
    h=raw(f/'m2_steps.f64' if m else d/'thread.f64',18)
    s=raw(Path(str(file)+'.sensing'),14)
    model=mj.MjModel.from_binary_path(str(p/'start/live.mjb'));scratch=mj.MjData(model)
    socket=np.array(read(p/'pickup/parameters.json')['socket'])
    with np.load(p/'start/carry.npz')as carry:
        mj.mj_setState(model,scratch,carry['live'],mj.mjtState.mjSTATE_INTEGRATION)
    def poses(i):
        scratch.qpos[:]=states[i,1:]
        mj.mj_kinematics(model,scratch)
        assert np.allclose(scratch.body('socket').xmat.reshape(3,3),socket[:3,:3],rtol=0,atol=1.e-10)
        ans=[]
        for name in ('instrumented_tool','ring','frozen_hand'):
            body=scratch.body(name)
            ans.append((float(-socket[:3,2]@(body.xpos-socket[:3,3])),socket[:3,:3].T@body.xmat.reshape(3,3)))
        assert abs(ans[0][0]-h[i,16])<.005
        assert abs(scratch.qpos[29]-b[i,3])<1.e-9
        return ans
    data=[];last=None
    for r in entries:
        j=int(r['index']);z=int(r['steps'])
        if not base<=j<=end:continue
        if not z:continue
        k=n+z
        assert k<=min(len(b),len(h),len(states))
        c=b[n:k];force=c[:,[16,10,4]]
        found=np.flatnonzero(np.max(force,axis=1)>0.)
        if len(found):last=int(found[-1])+n
        if j==base:
            begin=n;origin=k-1;reference=poses(origin)
        time=s[s[:,1]==j]
        row=dict(index=j,act=int(r['act']),n=z,t0=float(r['t0']),end=float(r['t1']),finger_steps=len(found),
                 end_depth=h[k-1,16],play=b[k-1,2],spin_deg=np.degrees(b[k-1,3]-b[origin,3]),
                 end_thread=h[k-1,9],active=int(h[k-1,13]),shift_N=float(np.max(c[:,7:20:6])),
                 hand_encoder_deg=float(time[-1,5]) if len(time)else None,
                 end_dps=np.degrees(b[k-1,3]-b[max(n,k-769),3])*7680/min(z-1,768)if z>=2 else None,
                 tool_delta_mm=h[k-1,16]-h[origin,16],collar_delta_mm=h[k-1,16]-h[origin,16]+b[k-1,2]-b[origin,2])
        current=poses(k-1)
        for name,(d0,r0),(d1,r1)in zip(('body','ring','hand'),reference,current):
            row[name+'_on_socket_mm']=d1-d0
            row[name+'_on_socket_deg']=float(-np.rad2deg(Rotation.from_matrix(r1@r0.T).as_rotvec()[2]))
        assert abs(row['ring_on_socket_deg']-row['body_on_socket_deg']-row['spin_deg'])<.05
        data.append(row);n=k
    # shell tilt can affect the axial projection. The preceding sum is
    # a near-coaxial estimate, not a constraint.
    assert last is not None
    a=min(n-1,last+1);c=min(n-1,last+769)
    free=np.degrees(b[c,3]-b[a,3])*7680/(c-a) if c>a else None
    report=dict(controller=v,case=t,branch=mode,first=base,last=end,main=m,diagnostic=True,stage_steps=n-begin,
        peak=b[begin:n,[19,13,7]].max(0).tolist(),free_speed_dps=free,after_hold=n-1-last,trajectory=data,script=sha(Path(__file__)))
    if not m:
        test=read((O/v/'试段'/mode/f'{t}_{base}_{end}.json'))
        assert not test['score'] and test['streams']['2.f64']['common']>=origin+1
        report['candidate']=test['plan']['program']['program']
        report['match_steps']=test['streams']['2.f64']['common']
        report['triggered']=len(test['alerts'])
    else:
        report['trajectory_start']=sha(f/f'trajectory.csv.at_{base}')
    if save:write(O/v/'释放运动'/f'{t}_{base}_{end}_{mode}.json',report)
    print(mode,'free dps',round(free,4)if free is not None else None,'delta at end (deg/mm/mm)',np.round([row['spin_deg'],row['tool_delta_mm'],row['collar_delta_mm']],5),'thread',round(row['end_thread'],3),'peak',np.round(report['peak'],3))
    return report
if __name__=='__main__':
    assert __debug__
    for k in sys.argv[1:]:capture('P57','C_L03',118,125,k,True)
