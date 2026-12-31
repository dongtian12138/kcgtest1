"""Read-only checks of the transmitted palm setpoint at integration
snapshots and sampled motion. The two quantities are kept distinct."""
from 进度 import *
import struct,mujoco as mj
def check(v,t,trial):
    root=D/v/trial
    assert root.resolve().is_relative_to(D/v) and not trial.startswith('/')
    p,g,o=paths(v,t)
    d=root/'记录'
    assert d.exists()and read(d/'run.json')['warnings']==[]
    submitted=read(root/'登记.json')
    assert submitted.get('grade',submitted.get('scored'))==False
    m=mj.MjModel.from_binary_path(str(p/'start/live.mjb'))
    flag=mj.mjtState.mjSTATE_INTEGRATION;n=mj.mj_stateSize(m,flag)
    def load(x):
        with x.open('rb')as f:
            magic,idx,hz,count=struct.unpack('<iiii',f.read(16))
            assert (magic,hz,count)==(0x4c425236,7680,n)
            a=np.frombuffer(f.read(n*8),'<f8').copy()
        state=mj.MjData(m)
        mj.mj_setState(m,state,a,flag)
        return dict(idx=idx,key=x.name,hash=sha(x),desired=math.degrees(state.ctrl[7]),sample=np.degrees(state.qpos[[7,16]]).tolist())
    stations=[load(f)for f in sorted([*d.glob('trace.csv.rest_*'),*d.glob('trace.csv.at_*'),*(root/t/'finish').glob('trajectory.csv.at_*')])if f.suffix!='.ctrl']
    q=np.loadtxt(d/'trace.csv',skiprows=1,delimiter=',',usecols=[1,-23,-14])
    q[:,1:]=np.degrees(q[:,1:])
    w=raw(d/'trace.csv.guard',78);a=raw(d/'2.f64',22)
    h=raw(d/'thread.f64',18)
    pre=int(w[0,0])-round(w[0,3]*7680)
    assert len(w)==(pre+len(a))//32-pre//32 and len(a)==len(h)
    rolling=lambda y:(lambda z:(z[768:]-z[:-768])/768)(np.vstack([np.zeros((1,y.shape[1])),np.cumsum(y,axis=0)]))
    actions=[];x=0
    for row in lines(d/'trace.csv.forces'):
        i=int(row['index'])
        if i<0:continue
        first=x;x+=int(row['steps'])
        pose=q[q[:,0]==i,1:]
        if not len(pose):continue
        z=dict(op=i,act=int(row['act']),rows=len(pose),range=[float(np.min(pose)),float(np.max(pose))],
            mismatch_deg=float(abs(pose[:,0]-pose[:,1]).max()),final_deg=pose[-1].tolist())
        if z['act']==6:
            f=a[first:x,[19,13,7]]
            wave=w[w[:,1]==i]
            if len(f)>=768 and len(wave):
                k=wave[:,0].astype(int)-pre-1
                assert k.min()>=first and k.max()<x
                diff=a[k][:,[19,13,7]]-wave[:,58:61][:,::-1]
                z.update(max_step=f.max(0).tolist(),max_mean100=rolling(f).max(0).tolist(),
                     supervisor_max=wave[:,58:61][:,::-1].max(0).tolist(),same_tick_under_N=diff.max(0).tolist(),
                     contact_N=float(h[first:x,10].max()))
        actions.append(z)
    assert x==len(a)
    rec=dict(version=v,trial=t,probe=trial,source=sha(root/'登记.json'),code=sha(Path(__file__)),
         status='unscored',snapshots=stations,mechanical_samples=actions,
         note='q7 and q16 are sampled joint positions. ctrl[7] is the command at saved stations only. Same-tick deviations include sensor lag, not an error against a time-aligned estimate.')
    write(O/v/'掌轴核对'/trial/'记录.json',rec)
    print(trial,[(z['idx'],round(z['desired'],5))for z in stations])
    for z in actions:
        if z['act']==6:print(z['op'],np.round(z['range'],4),np.round(z.get('max_step',[]),2),np.round(z.get('supervisor_max',[]),2))
if __name__=='__main__':
    assert __debug__
    for path in sys.argv[3:]:check(*sys.argv[1:3],path)
