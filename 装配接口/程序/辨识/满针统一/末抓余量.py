"""Peak pressure and timing margins, computed independently of the guard.
Report continuous physical excursions separately from received packets."""
from 停转与确认 import *
def streak(q):
    e=np.diff(np.r_[0,q.astype(int),0]);a=np.flatnonzero(e>0);b=np.flatnonzero(e<0)
    return dict(total=int(q.sum()),longest=int((b-a).max())if len(a)else 0,segments=len(a))
def measure(t,mode,at,last):
    top,file=branch(t,mode,at,last);d=buffer(top);doc=read(file)
    assert not doc['scored']and doc['start']['state']==sha(top/'输入'/f'finish/trajectory.csv.at_{at}')
    for k,r in doc['signals'].items():assert r['sha']==sha(d/k)
    z=raw(d/'trace.csv.guard',78);x=raw(d/'2.f64',22);h=raw(d/'thread.f64',18)
    assert len(x)==len(h) and np.all(np.diff(z[:,0])==32.)
    ids=np.flatnonzero(z[:,71]>0)
    sample=np.flatnonzero(z[:,71]!=0)
    assert len(sample)==len(doc['events'])
    # Include the coast in the active interval and end at any actual
    # protection command. Trigger timing is read from the unedited ledger.
    stop=int(ids[0]+1) if len(ids) else len(z)
    drive=z[:stop]
    covered=drive[(drive[:,1]>=at)&(drive[:,1]<=at+2)]
    hi=covered[:,[60,59,58]]
    p=hi.max(axis=1)
    four=np.lib.stride_tricks.sliding_window_view(p,4)
    worst=int(np.argmax(four.min(1)))
    at_risk=covered[worst:worst+4]
    events=streak(p>30.)
    record=dict(parent=sha(file),source=sha(Path(__file__)),mode=mode,trial=t,score=False,
        reference_N=30.,finger_order='F1 F2 F3',actual_steps=len(x),received_packets=len(covered),
        physical_N=x[:,[19,13,7]].max(0).tolist(),normal_N=x[:,[16,10,4]].max(0).tolist(),
        physical_high=[streak(x[:,k]>30.) for k in (19,13,7)],raw_alerts=doc['events'],
        above_reference=events,critical_steps=at_risk[:,0].astype(int).tolist(),
        at_risk=at_risk[:,[60,59,58]].tolist(),max_of_4_min_N=float(four[worst].min()),
        margin_N=float(30.-four[worst].min()),fixture_N=float(x[:,[21,15,9]].max()),hold3=doc['retained3'])
    write(file.with_name(file.stem+'-余量.json'),record)
    print(mode,events,round(record['margin_N'],5),'actual longest ms',round(max(q['longest']for q in record['physical_high'])/7.68,3),'sum ms',round(sum(q['total']for q in record['physical_high'])/7.68,3))
if __name__=='__main__':assert __debug__;measure(*sys.argv[1:3],*map(int,sys.argv[3:]))
