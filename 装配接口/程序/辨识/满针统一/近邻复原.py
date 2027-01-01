"""Independent paired high-rate experiments on a naturally diverged regrasp.
Use the complete controller, hand, motor, noise and friction histories of
the execution in which this grip arose. Never substitute arm coordinates
or reset the contacts. Inputs are from a previous, explicitly ungraded probe.
"""
from 瞬态对照 import *
from 起扣复现 import pilot

def prepare():
    v,t='P56','C_L01'
    p,g,o=paths(v,t)
    tag=Path('跨抓/power_scan/C_L01_178_103680_198')
    note=read((O/v/tag).with_suffix('.json'))
    old=D/v/tag;u=old/'记录'
    assert not note['scored'] and sha(old/'登记.json')==note['registration']
    point=u/'trace.csv.at_193'
    times=lines(u/'trace.csv.forces')
    begin=sum(int(z['steps'])for z in times if 0<=int(z['index'])<193)
    count=int(next(z['steps']for z in times if z['index']=='193'))
    assert count>20000
    x=D/v/'邻握';root=x/t;root.mkdir(exist_ok=True,parents=True)
    for name in ['input.json','harness.json','wire_contact.json','start/live.mjb','start/arm.mjb','start/carry.npz',
                 'pickup/prefix.json','pickup/depth.npz','finish/request.json']:
        q=root/name;q.parent.mkdir(exist_ok=True,parents=True)
        if not q.exists():q.symlink_to(p/name)
        assert sha(q)==sha(p/name)
    q=root/'finish/trajectory.csv.at_193'
    if not q.exists():q.symlink_to(point)
    assert q.resolve()==point
    return v,t,root,u,point,begin,count
def test(mode,lo=0,hi=0):
    safety(D,306)
    v,t,root,u,point,begin,count=prepare()
    if not hi:hi=count
    assert lo%1920==0 and 0<=lo<hi and (mode=='exact' or lo>0)
    stem=Path('邻握')/(mode+'_'+str(lo)+'_'+str(hi))
    x=D/v/stem;ev=(O/v/stem).with_suffix('.json');d=x/'记录'
    h='exact_0_'+str(count)
    seed=D/v/'邻握'/h/'记录/trace.csv'
    if lo:
        prior=read(O/v/'邻握'/(h+'.json'));assert prior['exact']
        for tail in ('','.ctrl','.run'):
            name=Path(str(seed)+f'.dynamic_{lo}'+tail)
            assert sha(name)==prior['states'][name.name]
        if mode!='exact':assert read(O/v/'邻握'/('exact_'+str(lo)+'_'+str(count)+'.json'))['exact']
    # Original failure is on the unmodified later stroke of the power
    # variant. Its lost-grip behavior must be reproduced in the check.
    binary=lib(v,'power_scan'if mode=='exact'else mode)
    assert not d.exists()
    d.mkdir(parents=True)
    write(x/'登记.json',dict(point=sha(point),lo=lo,hi=hi,controller=read(binary.parent/'构建.json'),script=sha(Path(__file__)),
          source=sha(u.parent/'登记.json'),scored=False,clock=now()))
    os.environ.update(LOCAL_DIAGNOSTIC_OFFSET=str(lo),LOCAL_DIAGNOSTIC_LAG='0',LOCAL_DIAGNOSTIC_SEED=str(seed),
          J35_LAST_SLICE='193',J35_SLICE='0',REVIEW_TO=str(hi if mode!='exact' else 999999))
    print('local',mode,begin,count,lo,hi,flush=True)
    call(cmodel(v),root,d,193,binary)
    hist={}
    for name,w,k in sources:
        prior=pilot(v,u/name,w)
        if k==1:offset=begin
        else:
            z=lines(u/'trace.csv.forces')
            # Frames are indexed by emitted sample, not by end-of-grip
            # time. The initial saved phase is 32 tick aligned.
            offset=int(np.flatnonzero(prior[:,1]==193)[0])
        a=prior[offset+lo//k:offset+count//k];z=raw(d/name,w)
        if k!=1:assert (a[:,1]==193).all()
        length=min(len(a),len(z))
        diff=np.flatnonzero((a[:length].view('u8')!=z[:length].view('u8')).any(1))
        hist[name]=dict(common=int(diff[0])if len(diff)else length,n=len(z),expected=len(a),test=sha(d/name),
                      ref=hashlib.sha256(memoryview(a)).hexdigest())
    valid=all(k['test']==k['ref'] for k in hist.values())
    rows=raw(d/'2.f64',22);h=raw(d/'thread.f64',18)
    events=lines(d/'trace.csv.events')
    doc=dict(record=sha(x/'登记.json'),scored=False,exact=valid,streams=hist,peak=rows[:,[19,13,7]].max(0).tolist(),
          final=h[-1,16],stop=h[:,10].max(),n=len(rows),alerts=events,low=int(h[:,13].min()),
          states={p.name:sha(p)for p in d.glob('trace.csv.dynamic_*')})
    print(mode,'common',[k['common']for k in hist.values()],len(rows),'verified',valid,
        'peaks',np.round(doc['peak'],3),'events',len(events),'end',round(doc['final'],6))
    if mode=='exact':assert valid
    write(ev,doc)
if __name__=='__main__':assert __debug__;test(sys.argv[1],*map(int,sys.argv[2:]))
