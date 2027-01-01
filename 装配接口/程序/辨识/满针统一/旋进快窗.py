"""Bounded recovery of an irreversible force redistribution on a stored
real regrasp. The first run must reproduce the original whole stroke and
the second must reproduce the full suffix, without adjusting any signals.
No scores. Zero template images are used to drive a simulated arm action.
"""
from 同抓 import from_probe,closed_rows
from 瞬态对照 import *
from 受力全窗 import worst
from 抵肩窗口 import compile_one
import inspect
def compile_fast(v,mode):
    import 抵肩窗口 as rw
    src=inspect.getsource(compile_one)
    k="    src=once(src,'            if(j==at && i+1==std::stoi"
    src=once(src,k,'''    if 'bool high_effort=false;'in src:
        src=once(src,'            a2.values(m,COL);','            a2.fields(high_effort);\\n            a2.values(m,COL);')
'''+k)
    k="        if not(where/'build.json').exists():write(where/'build.json',reg)"
    src=once(src,k,'''        if 'optics' in want['assembly']:reg['optics']=want['assembly']['optics']
'''+k)
    scope=dict(vars(rw),version=v,folder=D/v/'旋进快窗')
    exec(compile(src,'<restore loaded digital controller>','exec'),scope)
    return scope['compile_one'](mode)

def window(v,t,a,b,begin,last,j,mode,offset=0,end=0):
    parent=a+'+'+b
    if not end:end=j
    origin,_,data,skip,pr,stamp,prior=from_probe(v,t,parent,begin,last,j,end,mode)
    assert pr==0 and offset>=0 and offset%1920==0 and (mode==b or offset>0) and j<=end
    item=read(prior.parent/'登记.json')
    assert item['case']==t and item['start']==begin and item['last']==last and item['candidate']==b
    assert not item['scored']and stamp.name.endswith('at_'+str(j))
    where=Path('旋进快窗')/f'{t}_{j}_{parent}'
    base=D/v/where;evid=O/v/where;k=mode+f'_{offset}_{end}'
    x=base/k;d=x/'记录';root=x/t
    record=evid/(k+'.json')
    ref=b+f'_0_{j}'
    seed=base/ref/'记录/trace.csv'
    if offset:
        signature=read(evid/(ref+'.json'))
        assert signature['equal']and signature['start']==sha(stamp)
        for ext in ('','.ctrl','.run'):
            cache=Path(str(seed)+f'.dynamic_{offset}'+ext)
            assert sha(cache)==signature['cache'][cache.name]
        if mode!=b:assert read(evid/(b+f'_{offset}_{j}.json'))['equal']
    if not d.exists():
        safety(D,306)
        solver=compile_fast(v,mode)
        key=read(solver.parent/'build.json')
        if mode==b:assert item['program']['program']==key['driver']
        pref=paths(v,t)[0]
        for f,digest in data['inputs'].items():
            if 'trajectory.csv'in f:continue
            loc=root/f;loc.parent.mkdir(exist_ok=True,parents=True)
            assert sha(pref/f)==digest
            loc.symlink_to(pref/f)
        f=root/'finish'/f'trajectory.csv.at_{j}';f.symlink_to(stamp)
        d.mkdir()
        write(x/'登记.json',dict(start=sha(stamp),old=sha(prior.parent/'登记.json'),program=key,offset=offset,scored=False,
            parent=parent,mode=mode,j=j,end=end,t=t,v=v,clock=now(),script=sha(Path(__file__))))
        os.environ.update(LOCAL_DIAGNOSTIC_OFFSET=str(offset),LOCAL_DIAGNOSTIC_LAG='0',LOCAL_DIAGNOSTIC_SEED=str(seed),
            J35_LAST_SLICE=str(end),J35_SLICE='0',REVIEW_TO='1000000')
        print('slice',mode,j,offset,end,'ungraded',flush=True)
        call(cmodel(v),root,d,j,solver)
    assert not read(d/'run.json')['warnings']
    original=next(x for x in lines(prior/'trace.csv.forces')if int(x['index'])==j)
    n=int(original['steps']);signals={}
    for name,w,s in sources:
        a=closed_rows(v,prior/name,w)
        if s==1:u=a[skip+offset:skip+n]
        else:
            i0,i1=np.searchsorted(a[:,1],[j,j+1])
            u=a[i0+offset//s:i1]
        z=raw(d/name,w);l=min(len(u),len(z))
        changed=np.flatnonzero((u[:l].view('u8')!=z[:l].view('u8')).any(1))
        same=int(changed[0])if len(changed)else l
        signals[name]=dict(common=same,prior=len(u),current=len(z),sha=sha(d/name))
    equal=all(z['common']==z['prior']==z['current']for z in signals.values())
    h=raw(d/'thread.f64',18);b0=raw(d/'2.f64',22)
    assert len(b0)==len(h)>0
    F=b0[:,[19,13,7]]
    events=lines(d/'trace.csv.events')
    ev=dict(scored=False,signals=signals,registration=sha(x/'登记.json'),start=sha(stamp),equal=equal,
           cache={f.name:sha(f)for f in d.glob('trace.csv.dynamic_*')},outcome=read(d/'run.json')['decision'],
           alerts=events,steps=len(h),offset=offset,min_pins=int(h[:,13].min()),seat_max=h[:,10].max(),seat_final=h[-1,10],
           actual_deg=np.degrees(b0[-1,3]-b0[0,3]),end_depth=h[-1,16],gain=h[-1,16]-h[0,16],peak=F.max(0).tolist(),
           mean100=[worst(y,100)[0]for y in F.T]if len(h)>=768 else [],transfer=lines(d/'trace.csv.qualification'))
    write(record,ev)
    print(mode,equal,len(h),'common',[x['common']for x in signals.values()],np.round(F.max(0),3),'alerts',len(events),'depth',round(h[-1,16],6),'max shoulder',round(h[:,10].max(),3))
    if mode==b:assert equal
if __name__=='__main__':
    assert __debug__
    v,t,a,b,start,last,j,mode,lo,last1=sys.argv[1:]
    window(v,t,a,b,int(start),int(last),int(j),mode,int(lo),int(last1))
