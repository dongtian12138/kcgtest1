"""Use the released geometric lower-bound calculation on each recorded
post-step pose. Offline only. This is not an entire-arm safety verdict."""
from 进度 import *
def check_run(v,t,mode):
    folder=O/v
    sub=list((folder/'同抓').glob('*/'+mode+'/'+t+'_*.json'))
    if not sub:sub=list((folder/'试段'/mode).glob(t+'_*.json'))
    ev,=sub
    assert not read(ev).get('scored',read(ev).get('score',True))
    d=D/ev.relative_to(O).with_suffix('')/'记录'
    counts=read(d/'receipt.json');assert not counts['scored'] and counts['registration']==sha(d.parent/'登记.json')
    file=d/'trace.csv.poses';dataset=raw(file,31);assert dataset.shape[0]==len(raw(d/'2.f64',22))
    p,g,_=paths(v,t);m=cmodel(v)
    cfg=read(p/'pickup/parameters.json')
    sys.path[:0]=[str(m/'finish'),str(m)]
    os.chdir(m)
    from clear import check_shell,transforms
    # All distal links including rigid and finger surface components.
    best={};rows=len(dataset)
    for a in range(0,rows,32768):
        samples=dataset[a:min(a+32768,rows)]
        w=transforms(samples)
        verified=check_shell(w,cfg,samples[:,0],scope=(11,13,16),resolution=.05)
        for k,r in verified.items():
            current=best.setdefault(k,dict(lower=1e6,upper=1e6,hits=0,time=None))
            current['lower']=min(current['lower'],r['lower_mm'])
            if r['upper_mm']is not None and current['upper']>r['upper_mm']:
                current.update(upper=r['upper_mm'],time=r['t'])
            current['hits']+=r['hits']
        del w
    lo=min(a['lower']for a in best.values());hi=min(a['upper']for a in best.values())
    peak=raw(d/'2.f64',22)[:,[9,15,21]].max()
    result=dict(grade=False,scope='only the three distal links',source=sha(ev),metadata=sha(p/'pickup/parameters.json'),motion=sha(file),
        method=sha(m/'finish/clear.py'),script=sha(Path(__file__)),steps=rows,start=float(dataset[0,0]),end=float(dataset[-1,0]),limits=best,
        forced_max=peak,prove_positive=bool(lo>0 and not peak),minimum_interval_mm=[lo,hi])
    write(folder/'松手检查'/mode/(ev.stem+'-有限法兰.json'),result)
    print(mode,rows,lo,hi,peak,result['prove_positive'])
if __name__=='__main__':assert __debug__;check_run(*sys.argv[1:])
