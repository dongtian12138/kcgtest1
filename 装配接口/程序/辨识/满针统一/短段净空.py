"""A pilot is never graded. Also screen its distal CAD surfaces with the
stock, full-run grouping error budget. Zero contact force, a pressure
release and a hands-free hold alone do not establish this extra margin.
"""
from 进度 import *
from 接触扇区 import get
import types
def check(v,t,s):
    cfg=spec(v)
    root=cmodel(v);p,_,_=paths(v,t)
    sys.path[:0]=[str(root/'finish'),str(root)]
    import path as trace
    from clear import transforms,check_shell,roster
    lib,=[name for name in cfg['compiled'] if name.startswith('spans-')]
    assert sha(root/'bin'/lib)==cfg['compiled'][lib]
    def builder(target):
        assert target=='spans'
        return root/'bin'/lib
    select=types.FunctionType(trace.select.__code__,dict(trace.select.__globals__,build=builder),
                   trace.select.__name__,trace.select.__defaults__)
    d=D/v/s/'记录';doc=O/v/(s+'.json')
    a=read(doc);e=read(d.parent/'登记.json')
    arm=read(p/'pickup/parameters.json');states=get(v,d/'trace.csv.poses',31)
    if Path(s).parts[0]=='接续试段':
        assert not e['scored']and not a['scored'] and e['trial']==t and a['version']==v
        assert a['registration']==sha(d.parent/'登记.json') and not read(d/'run.json')['warnings']
        record=a['streams']['trace.csv.poses']
        assert record['total']==len(states) and record['sha']==hashlib.sha256(states).hexdigest()
    else:
        assert not e['scored']and (a.get('entry')or a.get('plan'))==e and e['case']==t
        assert sha(d.parent/'登记.json')==read(d/'receipt.json')['registration']
        assert len(states)==a.get('steps',a.get('count'))
    idx,err=select(p,states,arm)
    assert np.max(err[8:21])<=.32
    counts=[int(k['steps'])for k in lines(d/'trace.csv.forces') if int(k['index'])>=0]
    assert sum(counts)==len(states)
    ends=np.cumsum(counts)
    idx=np.union1d(idx,np.r_[0,ends-1,ends[:-1]])
    q=states[idx]
    scope=tuple(roster.index(k)for k in ('f1Link3','f2Link2','f3Link3'))
    T=transforms(q);assert scope==(11,13,16)
    # Resolve the same FCL distances with the original 0.075 mm
    # grouping resolution. Use the full 0.32 budget for the conservative
    # short screen, even if the experiment is too short to approach it.
    probes=check_shell(T,arm,q[:,0],scope=scope,resolution=.075,error=err)
    for k,r in probes.items():
        i=roster.index(k.split('_',1)[-1])
        r['selected_displacement_mm']=err[i]
        r['short_bound_mm']=r['lower_mm']-err[i]
        r['budget_bound_mm']=r['lower_mm']-.32
    mini=min(q['budget_bound_mm']for q in probes.values())
    sample=min(q['upper_mm']for q in probes.values()if q['upper_mm']is not None)
    rec=dict(source=s,trial=t,host=v,formal=False,trace=sha(doc),evidence=sha(d.parent/'登记.json'),reader=sha(Path(__file__)),
      path=sha(root/'finish/path.py'),clear=sha(root/'finish/clear.py'),checker=cfg['compiled'][lib],
      samples=len(states),anchor_count=len(idx),eligible_distal_screen=bool(mini>0),
      lower_mm=mini,minimum_sample_mm=sample,scope=probes)
    write(O/v/'分段余量'/('-'.join(s.split('/'))+'.json'),rec)
    print(v,t,s.split('/')[-2],len(idx),'lower',round(mini,5),'sample',round(sample,5),mini>0)
if __name__=='__main__':assert __debug__;check(*sys.argv[1:4])
