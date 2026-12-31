"""Continue a torque-admittance diagnostic through regrasp or withdrawal.
Compare every overlapping step and retain the original, unmodified vote.
A diagnostic can never be recorded as an experiment from the tray."""
from 临界复算 import *
from 受力全窗 import worst
import 临界复算 as brief,inspect

def run(mode,offset,delay):
    assert mode.isidentifier()and offset in (61440,69120,71040)
    checkpoint=lookup/mode/(name_at(offset,delay)+'.json')
    near=read(checkpoint)
    assert near['lag']==delay and not near['scored'] and near['hold_packets']==24
    assert not near['alerts']and near['hold_seat_min']>0
    safety(D,308)
    directory=D/'P52/临界后段'
    def full(s):
        return once(insert(s),'            if(j==at+1 && i+1==p.sys.hz/10)return;','')
    env=dict(vars(brief),folder=directory,insert=full)
    exec(compile(inspect.getsource(compile_test),'<through release>','exec'),env)
    lib=env['compile_test'](mode)
    src=path(mode,offset,delay)
    inputs=read(src/'登记.json')
    assert inputs['controller']['program']==read(lib.parent/'构建.json')['program']
    assert sha(src/'登记.json')==near['registration']
    seed=path('pulse_speed',0,0)/'记录/trace.csv'
    for key,h in inputs['snapshot'].items():assert sha(seed.parent/key)==h
    key=name_at(offset,delay);dest=directory/mode/key;d=dest/'记录'
    d.mkdir(parents=True)
    os.environ.update(LOCAL_DIAGNOSTIC_OFFSET=str(offset),LOCAL_DIAGNOSTIC_LAG=str(delay),LOCAL_DIAGNOSTIC_SEED=str(seed),
                       J35_LAST_SLICE='198',J35_SLICE='0')
    write(dest/'登记.json',dict(scored=False,controller=read(lib.parent/'构建.json'),method=mode,from_tick=offset,lag=delay,
            code=sha(Path(__file__)),timing=sha(checkpoint),original=sha(parent/'登记.json'),time=now()))
    print('tail',mode,offset,delay,'unscored',flush=True)
    call(cmodel('P52'),parent/'C_L01',d,193,lib)
    assert not read(d/'run.json')['warnings']
    overlap={}
    for label,width,down in sources:
        a=raw(src/'记录'/label,width);b=raw(d/label,width)
        assert sha(src/'记录'/label)==near['streams'][label]['actual']
        assert len(a)==near['streams'][label]['length'] and len(b)>=len(a)
        assert np.array_equal(a.view('u8'),b[:len(a)].view('u8')),label
        overlap[label]=dict(count=len(a),total=len(b),hash=sha(d/label))
    u=raw(d/'thread.f64',18);contacts=raw(d/'2.f64',22)
    rows=lines(d/'trace.csv.forces');assert len(contacts)==len(u)==sum(int(q['steps'])for q in rows if int(q['index'])>=0)
    alerts=lines(d/'trace.csv.events');votes=lines(d/'trace.csv.regrasp');actions=lines(d/'trace.csv.qualification')
    leave=lines(d/'trace.csv.departure')
    permitted=any(int(v['release'])for v in votes)
    tail=u[-23040:];digit=contacts[:,[19,13,7]]
    verified=False;reading=None
    j=sum(int(r['steps'])for r in rows if 0<=int(r['index'])<198)
    if permitted:
        op=d/'camera/optics.jsonl';reading=json.loads(op.read_text().splitlines()[-1])
        verified=bool(not alerts and reading['compatible']and len(reading['evidence']['readings'])==2 and
             leave[-1]['observed']=='CLEAR'and int(leave[-1]['packets'])==720 and
             rows[-1]['index']=='-1'and int(rows[-1]['steps'])==23040 and not contacts[j:,[4,10,16,9,15,21]].any()
             and not (d/'cable_hand.f64').stat().st_size and (u[j:,9:11]>0).all()and (u[j:,13]==128).all()and (u[j:,14]>0).all())
    rec=dict(scored=False,decision=read(d/'run.json')['decision'],new_policy=mode,delay=delay,offset=offset,
        trial=sha(dest/'登记.json'),identical=overlap,peaks=digit.max(0).tolist(),peak100=[worst(g,100)[0]for g in digit.T],
        alarms=alerts,votes=votes,proof=actions,transfer=lines(d/'trace.csv.transfer_state'),departure=leave,camera=reading,
        permitted=permitted,local_only_verified=verified,shoulder_N=u[:,10].max(),end_N=u[-1,10],support_count=int(tail[:,13].min()),
        hand_free_min_N=u[j:,10].min()if j<len(u)else None)
    write(O/'P54/临界后段'/mode/(key+'.json'),rec)
    print('matched',len(contacts),permitted,verified,len(alerts),np.round(rec['peaks'],2),rec['end_N'],flush=True)
if __name__=='__main__':assert __debug__;run(sys.argv[1],*map(int,sys.argv[2:4]))
