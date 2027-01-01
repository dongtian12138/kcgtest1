"""Compare a verified route to a nearby independently evolved state at
the same grip. No state injection and no feedback from true shell angle."""
from 进度 import *
from 封存 import reference_rows
import mujoco as mj,struct
def one(v,t,experiment=None):
    p,g,o=paths(v,t)
    f=p/'finish/trajectory.csv' if not experiment else experiment/'trace.csv'
    y=lines(Path(str(f)+'.forces'));turn=193
    n=sum(int(e['steps'])for e in y if 0<=int(e['index'])<turn)
    end=n+int(next(e['steps']for e in y if int(e['index'])==turn))
    def read_block(tag,w,down=1):
        if experiment:
            a=raw(experiment/('trace.csv.'+tag if not tag.endswith('f64')else tag),w)
            return a[n//down:end//down]
        path=g/tag if tag=='2.f64'else (p/'finish/m2_steps.f64'if tag=='thread.f64'else Path(str(f)+'.'+tag))
        return reference_rows(v,t,path,w,n//down,end//down)
    s=read_block('sensing',14,32);a=read_block('guard',78,32)
    b=read_block('2.f64',22);h=read_block('thread.f64',18)
    assert len(a)==len(s)and np.array_equal(a[:,:2],s[:,:2]) and len(b)==len(h)
    model=mj.MjModel.from_binary_path(str(p/'start/live.mjb'));d=mj.MjData(model)
    at=Path(str(f)+'.at_'+str(turn));flag=mj.mjtState.mjSTATE_INTEGRATION
    with at.open('rb') as fd:
        magic,i,hz,k=struct.unpack('<4i',fd.read(16));assert (magic,i,hz,k)==(0x4c425236,turn,7680,mj.mj_stateSize(model,flag))
        mj.mj_setState(model,d,np.frombuffer(fd.read(8*k),'<f8').copy(),flag)
    mj.mj_fwdPosition(model,d);R=d.body('ring').xmat.reshape(3,3)
    H=R.T@d.body('frozen_hand').xmat.reshape(3,3);theta=math.degrees(math.atan2(H[1,0],H[0,0]))%45.
    xyz=R.T@(d.body('frozen_hand').xpos-d.body('ring').xpos)
    speed=s[:-1,10]-s[1:,10];first=np.flatnonzero(abs(speed*240.)>.05)[0]
    ids=np.flatnonzero((a[:,46:49]-.45*a[:,43:46]).min(1)>.64)
    pkr=np.max(a[:,58:61],axis=1)
    intervals=[.75,1.25,1.75,2.25,2.50,2.65,2.75,2.85,2.90,2.95,3.,3.05,3.15,3.25,3.4,3.5]
    samples=[]
    for atime in intervals:
        r=np.searchsorted(a[:,3],atime)
        if r>=len(s):break
        ix=int(np.rint(a[r,3]*7680))-1
        if ix>=len(b):break
        samples.append(dict(t=a[r,3],arm=s[r,5],requested=s[r,10],press=s[r,2],M=s[r,3],peak=pkr[r],axial=a[r,49:52][::-1].tolist(),
             current=b[ix,[19,13,7]].tolist(),advance=h[ix,16]-h[0,16],angle=float(np.rad2deg(b[ix,3]-b[0,3]))))
    mark=next(i for i in lines(Path(str(f)+'.datum'))if int(i['index'])==turn-3)
    return dict(anchor=sha(at),signals=hashlib.sha256(memoryview(s)).hexdigest(),steps=len(h),q_start=d.qpos[[7,9,13,16,18,28,29]].tolist(),ctrl=d.ctrl[7:11].tolist(),wrist_local=xyz.tolist(),phase=theta,
        lip=float(mark['observed']),onset=float(a[first,3]),contact=float(a[ids[0],3])if len(ids)else None,
        peak_risk=pkr.max(),measured_peak=b[:,7:20:6].max(),first_mm=h[0,16],last_mm=h[-1,16],first_angle_deg=np.degrees(b[0,3]),
        events=[i for i in lines(Path(str(f)+'.events'))if int(i['index'])==turn],samples=samples)
if __name__=='__main__':
    assert __debug__
    v='P56';t='C_L01'
    a=one(v,t);b=one(v,t,D/v/'跨抓/power_scan/C_L01_178_103680_198/记录')
    f=O/v/'同姿不同响应.json';write(f,dict(v=v,t=t,analyzer=sha(Path(__file__)),main=a,secondary=b,paired_at_turn=False))
    for z in [a,b]:print(z['phase'],z['onset'],z['contact'],z['first_mm'],z['last_mm'])
    for l,r in zip(a['samples'],b['samples']):print(*np.round([l['t'],l['M'],r['M'],l['peak'],r['peak'],l['angle'],r['angle']],3))
