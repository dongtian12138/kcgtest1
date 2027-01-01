"""Non-scoring geometric forecast. Reuse only the previously audited CAD
bounds on the bit-identical prefix. Recompute grouping on a new trajectory
starting at an ordinary anchor BEFORE its first physically different step.
Do not install a path, introduce a pose, or feed anything to the controller."""
from 进度 import *
from 接触扇区 import get
import types
def preview(v,t,name,j,last=None):
    if last is None:last=j+5
    p,_,o=paths(v,t);m=cmodel(v);cfg=spec(v)
    sys.path[:0]=[str(m/'finish'),str(m)]
    import path as trace
    from clear import check_shell,transforms,roster
    register=read(p/'manifest.json')
    for k in ('path.npz','pickup/parameters.json','start/live.mjb'):
        assert sha(p/k)==register[k]
    assert read(o/'整程.json')['short_verified']and read(o/'实际装载.json')['manifest']==sha(p/'manifest.json')
    case=f'试段/{name}/{t}_{j}_{last}';r=O/v/(case+'.json');u=read(r);f=D/v/case/'记录'
    assert not u['score']and u['clear3']and not u['alerts']and not u['fixture_steps']
    assert sha(f.parent/'登记.json')==u['inputs'] and u['plan']['inputs'][f'finish/trajectory.csv.at_{j}']==sha(p/'finish'/f'trajectory.csv.at_{j}')
    poses=get(v,f/'trace.csv.poses',31);z=u['streams']['trace.csv.poses']
    assert hashlib.sha256(poses).hexdigest()==z['sha']
    with np.load(p/'path.npz',allow_pickle=False)as original:
        samples=original['poses'];anchors=original['bound_anchor'];idx=original['rows'];ends=original['ends'];labels=original['labels'];budget=original['displacement']
    b=int(ends[list(labels).index('s'+str(j))-1])
    assert b==ends[-1]-read(o/'整程.json')['steps_7680']+u['plan']['pre_steps']
    frames=lines(f/'trace.csv.forces');length=[int(h['steps']) for h in frames if int(h['index'])>=0]
    # With a speed adjustment the first mismatch may be inside
    # the first active stroke. Require a byte-exact prefix instead
    # of assuming two entire first actions are always identical.
    from 封存 import reference_rows
    assert len(poses)==sum(length) and 0<z['common']<=len(poses)
    start=u['plan']['pre_steps']
    baseline=reference_rows(v,t,p/'finish/trajectory.csv.poses',31,start,start+z['common'])
    assert np.array_equal(baseline.view('u8'),poses[:z['common']].view('u8'))
    matches=np.flatnonzero(anchors & (idx>=b) & (idx<b+z['common']))
    assert len(matches)>=10
    at=matches[0];anchor=int(idx[at]-b)
    assert np.array_equal(samples[matches].view('u8'),poses[idx[matches]-b].view('u8'))
    lib,=[k for k in cfg['compiled']if k.startswith('spans-')]
    def loader(k):
        assert k=='spans'and sha(m/'bin'/lib)==cfg['compiled'][lib]
        return m/'bin'/lib
    choose=types.FunctionType(trace.select.__code__,dict(trace.select.__globals__,build=loader),trace.select.__name__,trace.select.__defaults__)
    input=read(p/'pickup/parameters.json')
    y,err=choose(p,poses[anchor:],input)
    y+=anchor
    assert np.array_equal(y[y<z['common']],idx[matches]-b)
    end=np.cumsum(length)
    y=np.union1d(y,np.r_[end-1,end[:-1]])
    y=y[y>=anchor]
    pts=np.vstack((samples[:at],poses[y]))
    assert np.all(np.diff(pts[:,0])>0)and np.max(abs(np.diff(pts[:,0])))<.026
    err=np.maximum(budget,err)
    assert max(err[8:21])<=.32
    raw=check_shell(transforms(pts),input,pts[:,0],scope=tuple(roster.index(k)for k in ('f1Link3','f2Link2','f3Link3')),resolution=.075,error=err)
    lo=min(w['lower_mm']-.32 for w in raw.values());seen=min(w['upper_mm']for w in raw.values()if w['upper_mm']is not None)
    audit=dict(scored=False,scope='distal CAD only',source=sha(Path(__file__)),original_path=register['path.npz'],pilot=sha(r),
       input_hash=u['inputs'],start=j,origin_global_row=b,prefix_anchor=at,prefix_rows=z['common'],
       anchors_identical=len(matches),observations=len(pts),worst_grouped_mm=lo,min_observed_mm=seen,collect=raw)
    write(O/v/('预检分组-'+name+'-'+t+'.json'),json.loads(json.dumps(audit,allow_nan=False,default=lambda x:x.item())))
    print(v,t,len(pts),len(matches),round(lo,6),round(seen,6))
if __name__=='__main__':assert __debug__;preview(*sys.argv[1:4],*map(int,sys.argv[4:]))
