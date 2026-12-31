"""A bounded late-drive queue perturbation for the unscored timing rig.
In contrast with the onset-only test, the queue starts during approach
and remains live across braking. A delayed start holds the last command.
A protection command cancels the queue. The plant is never modified."""
from 临界复算 import *
import 临界复算 as sample,inspect

def inject(s):
    s=insert(s)
    k='    for(int j=at;j<count;j++){'
    s=once(s,k,'''    std::array<Vec,65> transport_queue{};
    int issued=0;
'''+k)
    i=s.index('                if(mode==0 && consolidate && delay>0){')
    j=s.index('\n            }',i)
    return s[:i]+'''                if(delay>0 && !reg.active && !bridge.bad){
                    transport_queue[issued%65]=target;
                    if(issued>=delay && !p.servo.update(d->ctrl,transport_queue[(issued-delay)%65]))
                        throw std::runtime_error("arm travel");
                    ++issued;
                }else{
                    issued=0;
                    if(!p.servo.update(d->ctrl,target))throw std::runtime_error("arm travel");
                }'''+s[j:]

def run(mode,offset,delay):
    assert offset in (69120,71040) and 0<=delay<=64 and mode.isidentifier()
    source=path(mode,offset,0);same=lookup/mode/(source.name+'.json')
    ref=read(same)
    assert ref['lag']==0 and ref['hold_packets']==24
    inputs=read(source/'登记.json')
    assert sha(source/'登记.json')==ref['registration']
    home=D/'P52/旋入时序'
    env=dict(vars(sample),folder=home,insert=inject)
    exec(compile(inspect.getsource(compile_test),'<timing only>','exec'),env)
    lib=env['compile_test'](mode)
    assert read(lib.parent/'构建.json')['program']==inputs['controller']['program']
    seed=path('pulse_speed',0,0)/'记录/trace.csv'
    for key,h in inputs['snapshot'].items():assert sha(seed.parent/key)==h
    report=O/'P54/旋入时序'/mode;label=name_at(offset,delay)
    if delay:assert read(report/(name_at(offset,0)+'.json'))['identical']
    x=home/mode/label;d=x/'记录';safety(D,307)
    if not (d/'run.json').exists():
        d.mkdir(parents=True)
        write(x/'登记.json',dict(scored=False,reference=sha(same),binary=sha(lib),delay=delay,reader=sha(Path(__file__))))
        os.environ.update(LOCAL_DIAGNOSTIC_OFFSET=str(offset),LOCAL_DIAGNOSTIC_LAG=str(delay),LOCAL_DIAGNOSTIC_SEED=str(seed),
                       J35_LAST_SLICE='194',J35_SLICE='0')
        call(cmodel('P52'),parent/'C_L01',d,193,lib)
    assert not read(d/'run.json')['warnings']
    assert read(x/'登记.json')['binary']==sha(lib)
    signatures={k:sha(d/k)for k,*_ in sources}
    perfect=all(ref['streams'][k]['actual']==h for k,h in signatures.items())
    if delay==0:assert perfect
    h=raw(d/'thread.f64',18);a=raw(d/'2.f64',22);w=raw(d/'trace.csv.guard',78)
    late=w[w[:,1]==194]
    triggered=lines(d/'trace.csv.events')
    assert len(h)==len(a)>768 and len(late)==24
    peak=a[:,[19,13,7]].max(0).tolist()
    risk=w[:,58:61].max(axis=1)
    mask=np.diff(np.r_[0,(risk>30.).astype(int),0])
    longest=np.diff(np.flatnonzero(mask).reshape(-1,2),axis=1).max(initial=0)
    doc=dict(scored=False,version=mode,origin=offset,pipeline='arm target queue across approach and hold',
        lag=delay,delay_ms=delay/7.68,initial=sha(same),timing=sha(x/'登记.json'),streams=signatures,
        identical=perfect,events=triggered,instantaneous_N=peak,peak_estimate_N=risk.max(),steps=len(a),
        longest_consecutive=int(longest),peak_N=h[:,10].max(),seat_min_last100_N=h[-768:,10].min(),
        depth=h[-1,16],pin_min=int(h[:,13].min()))
    write(report/(label+'.json'),doc)
    print(mode,delay,'exact',perfect,'events',len(triggered),'true',np.round(peak,2),'risk',round(risk.max(),2),
          'over',longest,'min seat',round(doc['seat_min_last100_N'],2))
if __name__=='__main__':assert __debug__;run(sys.argv[1],*map(int,sys.argv[2:]))
