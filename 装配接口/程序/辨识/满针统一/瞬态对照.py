"""Read-only activation inputs, bounded force diagnostics only.
Resume all dynamic filters, loaded ring states and pending physical motion.
The short response cannot be used by a primary trial or its grading code."""
from 临界复算 import sources,insert,once
from 试段 import *
import time
def lib(v,mode):
    ref=tool(v,mode).parent
    m=cmodel(v);folder=D/v/'局部仪表'/mode
    folder.mkdir(parents=True,exist_ok=True)
    text=insert((ref/'slice.cpp').read_text())
    text=once(text,'advance,rotation,jam,previous_ramp,removed,brake_start,carrying,carry_until,',
        'advance,rotation,jam,previous_ramp,removed,brake_start,returned,carrying,carry_until,')
    text=once(text,'(i==61440 || i==69120 || i==71040)','(i%1920==0 && i>=9600)')
    text=once(text,'            if(j==at+1 && i+1==p.sys.hz/10)return;',
        '            if(j==at && i+1==std::stoi(std::getenv("REVIEW_TO")))return;')
    sdk=Path(mj.__file__).resolve().parent
    name=folder/'transient.cpp';binary=folder/'transient.so'
    with (folder/'锁').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not binary.exists():
            name.write_text(text)
            sp.run(['g++','-std=c++17','-march=native','-fPIC','-shared','-fno-gnu-unique','-Wl,-Bsymbolic','-I'+str(ref),
                    '-I'+str(m/'finish'),'-O3','-ffp-contract=off','-I'+str(sdk/'include'),'-I'+str(m/'physics'),'-I'+str(m/'control'),
                     name,sdk/'libmujoco.so.3.3.7','-Wl,-rpath,'+str(sdk),*flags(m/'finish'),'-o',binary],check=True)
        assert name.read_text()==text
        card=dict(assembly=read(ref/'build.json'),observer=sha(name),lib=sha(binary))
        if not(folder/'构建.json').exists():write(folder/'构建.json',card)
        assert card==read(folder/'构建.json')
    return binary

def address(v,t,j,mode,lo,hi):
    k=Path('瞬态')/f'{t}_{j}'/(mode+f'_{lo}_{hi}')
    return D/v/k,O/v/k.with_suffix('.json')

def run(v,t,j,mode,lo,hi):
    assert 0<=lo<hi<=240000 and lo%1920==0 and hi%32==0
    assert (not lo and mode=='exact')or lo>=9600
    p,g,o=paths(v,t);m=cmodel(v)
    assert read(o/'登记.json')['from_tray']
    records=lines(p/'finish/trajectory.csv.forces')
    begin=sum(int(a['steps'])for a in records if 0<=int(a['index'])<j)
    count=int(next(a['steps']for a in records if int(a['index'])==j))
    assert not any(float(z['command_deg'])<0 for z in lines(p/'finish/trajectory.csv.policy')if int(z['index'])<j and z['record']=='turn')
    assert begin>0 and m.is_dir()
    seed=p/f'finish/trajectory.csv.at_{j}'
    stamp=sha(seed);expected=((count+31)//32)*32
    a0,z0=address(v,t,j,'exact',0,expected)
    guard=a0/'记录/trace.csv'
    if not lo:assert hi==expected
    if lo:
        registered=read(z0)
        assert registered['exact'] and registered['station']==stamp
        for ext in ('','.run','.ctrl'):
            state=Path(str(guard)+f'.dynamic_{lo}'+ext)
            assert sha(state)==registered['states'][state.name]
        if mode!='exact':assert read(address(v,t,j,'exact',lo,expected)[1])['exact']
    if mode=='exact':assert hi==expected
    safety(D,306)
    x,out=address(v,t,j,mode,lo,hi);d=x/'记录'
    assert not d.exists()
    binary=lib(v,mode)
    d.mkdir(parents=True)
    protocol=dict(base=v,t=t,action=j,mechanism=mode,start=lo,until=hi,physical_begin=begin,total=count,
          fresh=False,score=False,station=stamp,observer=sha(Path(__file__)),candidate=read(binary.parent/'构建.json'),
          parent=sha(o/'登记.json'),seam=sha(z0)if lo else None,time=now())
    write(x/'登记.json',protocol)
    os.environ.update(LOCAL_DIAGNOSTIC_OFFSET=str(lo),LOCAL_DIAGNOSTIC_LAG='0',LOCAL_DIAGNOSTIC_SEED=str(guard),
          J35_LAST_SLICE=str(j),J35_SLICE='0',REVIEW_TO=str(hi if mode!='exact' else 999999))
    print('bounded',v,t,j,mode,lo,hi,'prior',begin,'span',count,flush=True)
    start=time.monotonic()
    call(m,p,d,j,binary)
    elapsed=time.monotonic()-start
    assert sha(seed)==stamp and not read(d/'run.json')['warnings']
    hist={}
    for k,w,stride in sources:
        archive=g/k if k=='2.f64'else p/'finish'/('m2_steps.f64'if k=='thread.f64'else k.replace('trace','trajectory'))
        if lo:
            src=a0/'记录'/k
            assert registered['physical'][k]['original']==sha(src)
            reference=raw(src,w)[(begin+lo)//stride-begin//stride:]
        else:
            from 封存 import reference_rows
            reference=reference_rows(v,t,archive,w,begin//stride,(begin+count)//stride)
        z=raw(d/k,w)
        n=min(len(reference),len(z))
        diff=np.flatnonzero((reference[:n].view('u8')!=z[:n].view('u8')).any(1))
        hist[k]=dict(common=int(diff[0])if len(diff)else n,expected=len(reference),rows=len(z),
            test=sha(d/k),original=hashlib.sha256(reference.tobytes()).hexdigest())
    exact=all(w['test']==w['original']for w in hist.values())
    b=raw(d/'2.f64',22);h=raw(d/'thread.f64',18);y=raw(d/'trace.csv.guard',78)
    assert len(b)==len(h)>10 and len(y)>1
    events=lines(d/'trace.csv.events')
    result=dict(registration=sha(x/'登记.json'),scored=False,start=lo,stop=lo+len(b),exact=exact,station=stamp,
        states={p.name:sha(p)for p in d.glob('trace.csv.dynamic_*')},physical=hist,elapsed_s=elapsed,events=events,
        admission=read(d/'run.json')['decision'],peak=b[:,[19,13,7]].max(0).tolist(),risk=y[:,58:61].max(0)[::-1].tolist(),
        spin_delta_deg=float(np.degrees(b[-1,3]-b[0,3])),advance=float(h[-1,16]-h[0,16]),thread_N=float(h[:,9].max()),
        end_body=float(h[-1,16]),pairs=int(h[:,13].min()),shoulder_N=float(h[:,10].max()))
    print('match',exact,[z['common']for z in hist.values()], [z['expected']for z in hist.values()],flush=True)
    if mode=='exact':assert exact
    write(out,result)
    print('samples',len(b),'s',round(elapsed,1),'tip',np.round(result['peak'],2),'risk',np.round(result['risk'],2),
          'alarm',len(events),'motion',round(result['spin_delta_deg'],3),round(result['advance'],6),flush=True)
if __name__=='__main__':
    assert __debug__
    v,t,j,mode,lo,hi=sys.argv[1:]
    run(v,t,int(j),mode,int(lo),int(hi))
