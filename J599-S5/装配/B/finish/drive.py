"""Resume physical integration exactly, changing only step size and the control phase."""
from pathlib import Path
import tempfile,os,sys,csv,shutil,ctypes as c, argparse,time
import numpy as np,mujoco as mj
from twin.dynamics import residual
from branch.ready import save,sha,read as read_record,require

work=Path(__file__).resolve().parent
STATE=mj.mjtState.mjSTATE_INTEGRATION
def read(source,name,arr):
    m=mj.MjModel.from_binary_path(str(source/(name+'.mjb')))
    d=mj.MjData(m)
    states=arr[name]
    mj.mj_setState(m,d,states,STATE)
    assert np.array_equal(unpack(m,d),states)
    return m,d

def unpack(m,d):
    a=np.zeros(mj.mj_stateSize(m,STATE))
    mj.mj_getState(m,d,a,STATE)
    return a

def copy_prefix(original,dest,n,suffix_at=None):
    with open(original,'rb') as source,open(str(dest)+'.merge','xb') as f:
        while n:
            data=source.read(min(n,2**20))
            require(data,'动作边界记录不完整')
            f.write(data)
            n-=len(data)
        if suffix_at is not None:
            with open(dest,'rb') as suffix:
                suffix.seek(suffix_at)
                shutil.copyfileobj(suffix,f)
    os.replace(str(dest)+'.merge',dest)


def drive(source,dest,actions,mesh='socket',stride=24,fast=1,sub=1,insert=15,branch=None,policy='L'):
    with np.load(source/'carry.npz')as s:
        m,d=read(source,'live',s)
        k,enc=read(source,'arm',s)
        wire=s['wire'].copy()
        require(wire.shape==(1280,) and wire[22]==394550. and np.isfinite(wire).all(),'动态线束状态非法')
        line=str(s['line']).encode()
        estimate=s['estimate']
    if sub not in (1,2,4,8):raise ValueError(sub)
    m.opt.timestep=k.opt.timestep=1./(1920*sub)
    from native import build
    code=build()
    F=c.CDLL(str(code)).screw
    P,I,S=c.c_void_p,c.c_int,c.c_char_p
    F.argtypes=[P]*5+[S,P,I,P,I,P,I,S,S,I,I,I,S,I,P,S];F.restype=I
    trace=dest/'trajectory.csv'
    dest.mkdir(parents=True,exist_ok=False)
    y=np.zeros((len(actions),24))
    for k1,r in enumerate(actions):y[k1,:len(r)]=r
    out=np.zeros_like(y)
    msg=c.create_string_buffer(512)
    noise=residual()
    p=work/(mesh+'.bin')
    request=dict(model=sha(p),initial=sha(source/'carry.npz'),actions=actions,lib=sha(code),
                 bridge_stress=bool(os.getenv('J_BRIDGE_STRESS')),fast=fast,stride=stride,sub=sub,insert=insert,policy=policy)
    from cable_view import capture
    request['corridor']=capture(d.qpos.copy(),wire,source,dest)
    steering=np.ascontiguousarray(request['corridor']['parameters'],dtype=np.float64)
    at,station=0,''
    if branch:
        at,station=checkpoint(branch,request)
        request.update(resume_index=at,resume_sha=sha(station))
        print('从已核对的动作起点继续',at,flush=True)
    save(dest/'request.json',request)
    t=time.perf_counter()
    rc=F(m._address,d._address,k._address,enc._address,wire.ctypes.data,line,
         noise.ctypes.data,len(noise),y.ctypes.data,len(y),out.ctypes.data,stride,os.fsencode(trace),
         os.fsencode(p),fast,insert,at,os.fsencode(station),{'L':13}[policy],steering.ctypes.data,msg)
    elapsed=time.perf_counter()-t
    if branch:
        prepend(branch,dest,at,sub)
    np.savetxt(dest/'phases.csv',out,delimiter=',',comments='',header='stop,t0,duration,depth,play,spin,thread,seat,jaw,guide,hand,thread_gap,guide_gap,jaw_gap,force,torque,turn_cmd,turn_total,advance_max,advance_end,stroke,stall_time,checks,rewind_z')
    np.savez(dest/'carry.npz',live=unpack(m,d),arm=unpack(k,enc),line=line.decode(),wire=wire,estimate=estimate)
    save(dest/'end.json',dict(result=msg.value.decode() if rc else 'recorded',t=d.time,wall=elapsed,trace=sha(trace)))
    if rc:raise RuntimeError(msg.value.decode())
    return out
def checkpoint(folder,request):
    old=read_record(folder/'request.json')
    for key in ('model','initial','lib','fast','stride','sub','insert','policy','corridor','bridge_stress'):
        require(old.get(key)==request[key],f'接续的 {key} 与原运行不一致，请从取件或入键后复跑')
    n=0
    for prev,new in zip(old['actions'],request['actions']):
        if prev!=new:break
        n+=1
    stations={int(f.name.split('_')[-1]):f for f in folder.glob('trajectory.csv.at_*')}
    eligible=[i for i in stations if 0<i<=n and i<len(request['actions'])]
    require(bool(eligible),'变化早于首个相同的换抓点，使用 --reuse 从入键后开始')
    at=max(eligible)
    return at,stations[at]


def prepend(folder,dest,at,sub):
    """Only pre-branch evidence is reused. At and after the fork all rows are new."""
    with (folder/'trajectory.csv.forces').open() as fp:
        steps=sum(int(row['steps']) for row in csv.DictReader(fp) if 0<=int(row['index'])<at)
    require(steps>0,'接续缺少前段')
    def combine(ext,n=0):
        key='trajectory.csv'+ext
        out=dest/key
        tmp=dest/(key+'.merge')
        with (folder/key).open('rb') as original, out.open('rb') as suffix, tmp.open('xb') as fp:
            if n:
                while n:
                    piece=original.read(min(n,2**20))
                    require(piece,'前段积分状态缺失')
                    fp.write(piece)
                    n-=len(piece)
            else:
                header=original.readline()
                require(header==suffix.readline(),'前后记录格式不同')
                fp.write(header)
                for row in original:
                    i=int(row.split(b',',2)[1 if ext in ('','.events') else 0])
                    if i<0 or i>=at:break
                    fp.write(row)
            shutil.copyfileobj(suffix,fp)
        os.replace(tmp,out)
    combine('')
    combine('.forces')
    combine('.poses',steps*31*8)
    combine('.mesh',steps*4*8)
    combine('.ticks',(steps//(8*sub))*29*8)
    combine('.policy')
    combine('.lock')
    combine('.bridge',steps*1000//(1920*sub)*5*8)
    combine('.equilibrium')
    combine('.preload')
    combine('.reserve')
    combine('.unload')
    combine('.engagement')
    combine('.datum')
    combine('.transfer_state')
    combine('.events')
    combine('.sensing',(steps//(8*sub))*14*8)
    combine('.allocation',(steps//(8*sub))*24*8)
    combine('.guard',(steps//(8*sub))*78*8)
    combine_m2=folder/'m2_steps.f64'
    copy_prefix(combine_m2,dest/'m2_steps.f64',steps*18*8,0)
    with np.load(folder.parent/'start/carry.npz') as v:
        t0=v['live'][0];early_steps=int(round(t0*1920));early_rod=int(v['wire'][86])
    rod=np.memmap(folder.parent/'harness.f64',mode='r',dtype='<f8').reshape(-1,240)
    first=int(np.searchsorted(rod[:,0],t0+steps/(1920*sub)-1.e-7))
    copy_prefix(folder.parent/'harness.f64',dest.parent/'harness.f64',first*240*8,early_rod*240*8)
    copy_prefix(folder.parent/'digits.f32',dest.parent/'digits.f32',(early_steps+steps)*24*4,early_steps*24*4)
    for name,col in [('digits.f32.hand',54),('digits.f32.contact',30),('digits.f32.split',24)]:
        copy_prefix(folder.parent/name,dest.parent/name,(early_steps+steps)*col*4,early_steps*col*4)
    for name,col in [('digits.f32.fixture',18),('cable_hand.f64',40)]:
        def index(f):
            if not f.stat().st_size:return 0
            stamps=np.memmap(f,mode='r',dtype='<f8').reshape(-1,col)[:,0]
            if name.endswith('fixture'):t=early_steps+steps if f.parent==folder.parent else early_steps
            else:t=t0+(steps/(1920*sub)if f.parent==folder.parent else 0.)-1.e-7
            return int(np.searchsorted(stamps,t))*col*8
        copy_prefix(folder.parent/name,dest.parent/name,index(folder.parent/name),index(dest.parent/name))
    if (folder.parent/'orbit.f64').is_file():copy_prefix(folder.parent/'orbit.f64',dest.parent/'orbit.f64',first*42*8,early_rod*42*8)
    for f in [*folder.glob('trajectory.csv.at_*'),*folder.glob('trajectory.csv.transfer_at_*')]:
        if int(f.name.split('_')[-1])<at:
            shutil.copyfile(f,dest/f.name)
