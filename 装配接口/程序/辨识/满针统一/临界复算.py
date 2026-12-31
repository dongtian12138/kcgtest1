"""Exact, short, closed-loop method for comparing the contact transient.
Snapshots include the digital/actuator histories and all in-flight command
state. Isolated executable only. No user of this script can score a run."""
from 试段 import *
from 指令 import once
import time

folder=D/'P52/临界复算'
lookup=O/'P54/临界复算'
parent=D/'P52/同抓/swivel/shared_duty/C_L01_193_198'
post=D/'P52/卸载段/swivel/shared_duty/pulse_speed/C_L01_194_198'
sources=[('2.f64',22,1),('thread.f64',18,1),('trace.csv.guard',78,32),('trace.csv.sensing',14,32),('trace.csv.poses',31,1),('trace.csv.mesh',4,1)]
def insert(s):
    k='        for(int i=0;i<N;i++){'
    s=once(s,k,'''        const int initial=std::stoi(std::getenv("LOCAL_DIAGNOSTIC_OFFSET"));
        const int delay=std::stoi(std::getenv("LOCAL_DIAGNOSTIC_LAG"));
        if((j==at && (!support||!flat||mode!=6||r[2]<=0.))||delay<0||delay>64)
            throw std::runtime_error("diagnostic requires a loaded forward turn");
        auto capture=[&](int n,bool loading){
            auto base=std::string(loading?std::getenv("LOCAL_DIAGNOSTIC_SEED"):log)+".dynamic_"+std::to_string(n);
            Station(base,loading).visit(j,p,memory,a,sensor,wrist,out,daq,bridge,release,clamp,motion);
            exchange(base+".ctrl",loading,j);
            Station a2(base+".run",loading);
            a2.expect(0x50554c53);
            a2.expect(n);
            a2.fields(N,build_time,building,inputs,check,curve,redistributed,guided,zone_estimate,
               zone_original,stable,loss,back_push,initial_resistance,early_resistance,early_peak,early_retreat,
               opposed_at_start,advance,rotation,jam,previous_ramp,removed,brake_start,carrying,carry_until,
               measured_start,brake_time,short_load,recent_sum,recent_packets,center_open,view_time,
               yielding,recede,aperture,light_origin,before_brake,brake_block,settle_blocks,waiting_for_rest,
               load_report,denied,tripod::braced,tripod::probe_pressure,tripod::reference_torque,tripod::bridge_uncertainty);
            a2.values(m,COL);
            a2.expect(0x50554c54);
        };
        std::array<Vec,65> slots{};
        const int offset=j==at?initial:0;
        if(offset>0)capture(offset,true);
        for(int i=offset;i<N;i++){
            if(j==at && initial==0 && (i==61440 || i==69120 || i==71040))capture(i,false);
''')
    k='                if(!p.servo.update(d->ctrl,target))throw std::runtime_error("arm travel");'
    s=once(s,k,'''                if(mode==0 && consolidate && delay>0){
                    slots[i%65]=target;
                    if(i>=delay&&!p.servo.update(d->ctrl,slots[(i-delay)%65]))throw std::runtime_error("arm travel");
                }else if(!p.servo.update(d->ctrl,target))throw std::runtime_error("arm travel");''')
    return once(s,'            if(stop)break;','''            if(j==at+1 && i+1==p.sys.hz/10)return;
            if(stop)break;''')

def compile_test(mode):
    assert mode.isidentifier()
    ref=tool('P52',mode).parent
    doc=read(ref/'build.json')
    if mode=='pulse_speed':assert doc==read(post/'登记.json')['program']
    x=folder/mode;x.mkdir(exist_ok=True,parents=True)
    source=insert((ref/'slice.cpp').read_text())
    m=cmodel('P52');f=m/'finish';sdk=Path(mj.__file__).resolve().parent
    name=x/'dynamic.cpp';lib=x/'dynamic.so'
    with (x/'锁').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not lib.exists():
            name.write_text(source)
            sp.run(['g++','-std=c++17','-march=native','-fPIC','-shared','-fno-gnu-unique','-Wl,-Bsymbolic',
                '-I'+str(ref),'-I'+str(f),'-O3','-ffp-contract=off','-I'+str(sdk/'include'),'-I'+str(m/'physics'),'-I'+str(m/'control'),
                name,sdk/'libmujoco.so.3.3.7','-Wl,-rpath,'+str(sdk),*flags(f),'-o',lib],check=True)
        assert name.read_text()==source
        meta=dict(source=sha(name),lib=sha(lib),program=doc)
        if not (x/'构建.json').exists():write(x/'构建.json',meta)
        assert meta==read(x/'构建.json')
    return lib
def name_at(offset,delay):return f'begin_{offset}_lag_{delay}'
def path(mode,offset,delay):return folder/mode/name_at(offset,delay)
def launch(mode,offset,delay):
    assert offset in (0,61440,69120,71040)and 0<=delay<=64
    if not offset:assert mode=='pulse_speed'and delay==0
    safety(D,307)
    lib=compile_test(mode)
    template=parent/'C_L01'
    orig=read(parent/'登记.json')
    assert all(sha(template/k)==h for k,h in orig['signals'].items())
    key=name_at(offset,delay)
    x=path(mode,offset,delay);d=x/'记录'
    seed=path('pulse_speed',0,0)/'记录/trace.csv'
    if offset:
        payload=[Path(str(seed)+f'.dynamic_{offset}'+k)for k in ('','.ctrl','.run')]
        archived={p.name:sha(p)for p in payload}
        old=read(lookup/'pulse_speed'/(name_at(0,0)+'.json'))
        assert old['exact']and all(old['snapshots'][k]==s for k,s in archived.items())
        if mode!='pulse_speed' or delay:
            assert read(lookup/'pulse_speed'/(name_at(offset,0)+'.json'))['exact']
    else:archived={}
    d.mkdir(parents=True)
    os.environ.update(LOCAL_DIAGNOSTIC_OFFSET=str(offset),LOCAL_DIAGNOSTIC_LAG=str(delay),LOCAL_DIAGNOSTIC_SEED=str(seed),
       J35_LAST_SLICE='194',J35_SLICE='0')
    write(x/'登记.json',dict(scored=False,controller=read(lib.parent/'构建.json'),method=mode,
        from_hold=False,original=sha(parent/'登记.json'),reference=sha(post/'登记.json'),snapshot=archived,offset=offset,delay=delay,
        code=sha(Path(__file__)),time=now()))
    print('transient only',mode,offset,delay,flush=True)
    t=time.monotonic()
    call(cmodel('P52'),template,d,193,lib)
    check_window(mode,offset,delay,time.monotonic()-t)
def check_window(mode,offset,delay,elapsed=0.):
    x=path(mode,offset,delay);d=x/'记录';n=72000
    assert not read(d/'run.json')['warnings']
    meta=read(x/'登记.json');assert not meta['scored']
    hist={}
    for k,w,stride in sources:
        a=raw(parent/'记录'/k,w)[offset//stride:n//stride]
        b=raw(post/'记录'/k,w)[:768//stride]
        ref=np.vstack([a,b])
        now=raw(d/k,w)
        count=min(len(ref),len(now))
        where=np.flatnonzero((ref[:count].view('u8')!=now[:count].view('u8')).any(axis=1))
        hist[k]=dict(length=len(now),expected=len(ref),prefix=int(where[0])if len(where)else int(count),
                     actual=sha(d/k),reference=hashlib.sha256(ref.tobytes()).hexdigest())
    exact=all(z['reference']==z['actual']for z in hist.values())
    h=raw(d/'thread.f64',18);b=raw(d/'2.f64',22);w=raw(d/'trace.csv.guard',78)
    assert len(h)==len(b)>768
    sw=w[w[:,1]==194]
    doc=dict(mode=mode,steps=len(h),from_tick=offset,lag=delay,scored=False,actual_seconds=elapsed,registration=sha(x/'登记.json'),
       streams=hist,exact=exact,snapshots={p.name:sha(p)for p in d.glob('trace.csv.dynamic_*')},alerts=lines(d/'trace.csv.events'),
       peak_N=b[:,[19,13,7]].max(0).tolist(),hold_packets=len(sw),hold_guard=sw[:,58:61].max(1).tolist(),
       seat_peak=h[:,10].max(),hold_seat_min=h[-768:,10].min(),final_depth=h[-1,16],pairs=int(h[:,13].min()))
    print('prefixes',[z['prefix']for z in hist.values()],'match',exact,'duration',round(elapsed,2),'n',len(h),
          'alerts',len(doc['alerts']),'peak',np.round(doc['peak_N'],3),'minseat',round(doc['hold_seat_min'],4),flush=True)
    if mode=='pulse_speed'and delay==0:assert exact
    write(lookup/mode/(x.name+'.json'),doc)
if __name__=='__main__':
    assert __debug__
    job,mode=sys.argv[1:3];assert job in ('compile_test','launch','check_window')
    globals()[job](mode,*map(int,sys.argv[3:]))
