"""Bounded test of a force-distribution or contact retention policy.
Restore an exactly validated loaded transient, run past its next release
or regrasp, and require the complete first action to match the short trial.
No monitored quantity enters the controller or a scored trajectory.
"""
from 瞬态对照 import *
def branch(v,t,j,mode,lo,hi,last,peer=None):
    p,g,o=paths(v,t);m=cmodel(v)
    assert last>j and lo>0
    assert peer is None or (mode=='refresh_pose'and peer=='power_scan')
    base,out=address(v,t,j,peer or mode,lo,hi)
    short=read(out);inputs=read(base/'登记.json')
    assert not short['scored']and not short['events'] and short['admission']=='recorded'
    assert short['registration']==sha(base/'登记.json') and short['station']==sha(p/f'finish/trajectory.csv.at_{j}')
    assert len(lines(base/'记录/trace.csv.forces'))==1
    expected=(inputs['total']+31)//32*32
    profile=read(address(v,t,j,'exact',lo,expected)[1])
    assert profile['exact']
    b0,z0=address(v,t,j,'exact',0,expected)
    table=read(z0)
    assert table['exact']and sha(z0)==inputs['seam']
    seed=b0/'记录/trace.csv'
    for a in ('','.ctrl','.run'):
        f=Path(str(seed)+f'.dynamic_{lo}'+a)
        assert sha(f)==table['states'][f.name]
    binary=lib(v,mode)
    if peer is None:assert sha(binary)==inputs['candidate']['lib']
    else:
        assert sha(lib(v,peer))==inputs['candidate']['lib']
        # Before the roll loss both programs are algebraically identical.
        # Test, rather than assume, equality of all physical and command
        # samples through the complete last pre-regrasp stroke.
        assert read(binary.parent/'构建.json')['assembly']['program']==hashlib.sha256(control(v,mode).encode()).hexdigest()
    safety(D,306)
    key=Path('跨抓')/mode/f'{t}_{j}_{lo}_{last}'
    x=D/v/key;d=x/'记录';d.mkdir(parents=True)
    write(x/'登记.json',dict(v=v,t=t,method=mode,action=j,start=lo,end=last,seed=sha(z0),
        source=sha(out),observer_reference=peer,binary=sha(binary),script=sha(Path(__file__)),scored=False,time=now()))
    os.environ.update(LOCAL_DIAGNOSTIC_OFFSET=str(lo),LOCAL_DIAGNOSTIC_LAG='0',LOCAL_DIAGNOSTIC_SEED=str(seed),
        J35_LAST_SLICE=str(last),J35_SLICE='0',REVIEW_TO='999999')
    print(mode,'unscored continuation',t,j,lo,last,flush=True)
    call(m,p,d,j,binary)
    channels={}
    for q,w,k in sources:
        a=raw(base/'记录'/q,w);b=raw(d/q,w)
        assert sha(base/'记录'/q)==short['physical'][q]['test']
        assert len(b)>=len(a)>0 and np.array_equal(a.view('u8'),b[:len(a)].view('u8')),q
        channels[q]=dict(prefix=len(a),steps=len(b),sha=sha(d/q))
    h=raw(d/'thread.f64',18);b=raw(d/'2.f64',22);tr=lines(d/'trace.csv.forces')
    assert len(h)==len(b)==sum(int(y['steps'])for y in tr if int(y['index'])>=0)
    z=blocks(d);alarm=lines(d/'trace.csv.events')
    report=dict(registration=sha(x/'登记.json'),scored=False,source=sha(out),code=sha(Path(__file__)),
           channels=channels,turns=z,events=alarm,trial=read(d/'run.json')['decision'],
           peaks=b[:,[19,13,7]].max(0).tolist(),end_mm=float(h[-1,16]),max_shoulder=h[:,10].max(),
           entry=lines(d/'trace.csv.regrasp'))
    write((O/v/key).with_suffix('.json'),report)
    print('start matches',channels['2.f64']['prefix'],'end',h[-1,16],'alerts',len(alarm),'peaks',np.round(report['peaks'],3))
    for s in z:print(s['index'],round(s['advance_mm'],5),round(s['relative_deg'],3),round(s['torque100_Nm'],3))
if __name__=='__main__':
    assert __debug__
    v,t,j,mode,lo,hi,last=sys.argv[1:8]
    branch(v,t,int(j),mode,int(lo),int(hi),int(last),*sys.argv[8:])
