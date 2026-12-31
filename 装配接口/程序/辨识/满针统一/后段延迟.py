"""Closed-loop auxiliary experiment with an actuator command FIFO across
the final loaded drive, hold, test, unload and withdrawal. No trajectory
or score is copied. The first 100 ms after the drive must also agree with
the independent short timing experiment using the same additional delay."""
from 临界复算 import *
from 受力全窗 import worst
import 临界复算 as sample,inspect
def pending(s):
    s=insert(s)
    s=once(s,'            if(j==at+1 && i+1==p.sys.hz/10)return;','')
    k='    for(int j=at;j<count;j++){'
    s=once(s,k,'''    int issued=0;
    std::array<Vec,65> command_pipe{};
    std::array<bool,65> valid_pipe{};
'''+k)
    k='            if(mode!=0||(consolidate&&!reg.active&&!bridge.bad)){'
    i=s.index(k);j=s.index('            m[2]=age;m[3]',i)
    return s[:i]+'''            const bool valid_now=mode!=0||(consolidate&&!reg.active&&!bridge.bad);
            if(valid_now){
                const double blend=spread?smooth(age/(.5*r[1])):j>5?1.:0.;
                command_pipe[issued%65]=channel.command(a.goal,blend);
            }
            valid_pipe[issued%65]=valid_now;
            if(reg.active || bridge.bad){
                if(valid_now && !p.servo.update(d->ctrl,command_pipe[issued%65]))throw std::runtime_error("arm travel");
                issued=0;
            }else{
                if(issued>=delay && valid_pipe[(issued-delay)%65] &&
                    !p.servo.update(d->ctrl,command_pipe[(issued-delay)%65]))throw std::runtime_error("arm travel");
                ++issued;
            }
'''+s[j:]

def run(mode,offset,delay):
    assert mode.isidentifier()and offset in (69120,71040) and 0<delay<=64
    label=name_at(offset,delay)
    ref=O/'P54/旋入时序'/mode/(label+'.json')
    previous=read(ref)
    assert previous['lag']==delay and not previous['events']and not previous['scored']
    src=D/'P52/旋入时序'/mode/label/'记录'
    inputs=read(path(mode,offset,0)/'登记.json')
    env=dict(vars(sample),folder=D/'P52/后段延迟',insert=pending)
    exec(compile(inspect.getsource(compile_test),'<complete transport timing>','exec'),env)
    lib=env['compile_test'](mode)
    assert read(lib.parent/'构建.json')['program']==inputs['controller']['program']
    seed=path('pulse_speed',0,0)/'记录/trace.csv'
    for k,h in inputs['snapshot'].items():assert sha(seed.parent/k)==h
    safety(D,308)
    home=lib.parent/label;d=home/'记录';d.mkdir(parents=True)
    write(home/'登记.json',dict(scored=False,timing='late drive until hand clear',reader=sha(Path(__file__)),offset=offset,lag=delay,
         controller=read(lib.parent/'构建.json'),onset=sha(ref),time=now()))
    os.environ.update(LOCAL_DIAGNOSTIC_OFFSET=str(offset),LOCAL_DIAGNOSTIC_LAG=str(delay),LOCAL_DIAGNOSTIC_SEED=str(seed),J35_LAST_SLICE='198',J35_SLICE='0')
    print('unscored',mode,offset,delay,flush=True)
    call(cmodel('P52'),parent/'C_L01',d,193,lib)
    compare(mode,offset,delay)
def compare(mode,offset,delay):
    lab=name_at(offset,delay)
    home=D/'P52/后段延迟'/mode/lab;d=home/'记录'
    ref=O/'P54/旋入时序'/mode/(lab+'.json');previous=read(ref)
    assert sha(ref)==read(home/'登记.json')['onset']
    src=D/'P52/旋入时序'/mode/lab/'记录'
    assert not read(d/'run.json')['warnings']
    streams={}
    for name,width,stride in sources:
        a=raw(src/name,width);b=raw(d/name,width)
        assert previous['streams'][name]==sha(src/name)
        assert len(a)>0 and len(b)>=len(a)and np.array_equal(a.view('u8'),b[:len(a)].view('u8')),name
        streams[name]=dict(prefix=len(a),n=len(b),digest=sha(d/name))
    h=raw(d/'thread.f64',18);b=raw(d/'2.f64',22);a=b[:,[19,13,7]]
    rows=lines(d/'trace.csv.forces');votes=lines(d/'trace.csv.regrasp');alarms=lines(d/'trace.csv.events')
    assert len(b)==len(h)==sum(int(x['steps'])for x in rows if int(x['index'])>=0)
    i=sum(int(x['steps'])for x in rows if 0<=int(x['index'])<198)
    positive=any(int(x['release'])for x in votes);proof=lines(d/'trace.csv.qualification');end=lines(d/'trace.csv.departure')
    ok=False
    if positive:
        op=json.loads((d/'camera/optics.jsonl').read_text().splitlines()[-1])
        ok=bool(not alarms and op['compatible']and len(op['evidence']['readings'])==2 and
            end[-1]['observed']=='CLEAR'and int(end[-1]['packets'])==720 and
            rows[-1]['index']=='-1'and int(rows[-1]['steps'])==23040 and
            (h[i:,9:11]>0).all()and (h[i:,13]==128).all()and (h[i:,14]>0).all()and
            not b[i:,[16,10,4,21,15,9]].any()and not (d/'cable_hand.f64').stat().st_size)
    doc=dict(scored=False,candidate=mode,stage=sha(home/'登记.json'),onset=sha(ref),streams=streams,lag=delay,offset=offset,
        alarms=alarms,proof=proof,votes=votes,release=positive,local_only_verified=ok,departure=end,peaks=a.max(0).tolist(),
        peak100=[worst(v,100)[0]for v in a.T],peak_stop_N=h[:,10].max(),end_stop_N=h[-1,10],end_n=int(h[-1,13]))
    write(O/'P54/后段延迟'/mode/(lab+'.json'),doc)
    print('matched',len(b),positive,ok,len(alarms),np.round(doc['peaks'],2),doc['end_stop_N'])
if __name__=='__main__':
    assert __debug__ and sys.argv[1]in ('run','compare')
    globals()[sys.argv[1]](sys.argv[2],int(sys.argv[3]),int(sys.argv[4]))
