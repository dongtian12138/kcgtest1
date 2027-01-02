"""Contact and clearance of an unscored change while unloaded.
The stock grouped CAD bound covers all recorded poses for the three
distal links. A second check uses individual physical poses near
the closest flange approach and the original 256-piece flange."""
from 交接后段预检 import *
import types
from 步间界限 import bounded
from 受力全窗 import worst

def shell(v,t,d,q,ends):
    root=cmodel(v);p,_,_=paths('P76',t)
    sys.path[:0]=[str(root/'finish'),str(root)]
    import path as trace
    from clear import transforms,check_shell,roster
    cfg=spec(v)
    lib,=[name for name in cfg['compiled']if name.startswith('spans-')]
    assert sha(root/'bin'/lib)==cfg['compiled'][lib]
    def build(target):
        assert target=='spans'
        return root/'bin'/lib
    select=types.FunctionType(trace.select.__code__,dict(trace.select.__globals__,build=build),
                   trace.select.__name__,trace.select.__defaults__)
    arm=read(p/'pickup/parameters.json')
    inds,err=select(p,q,arm)
    assert np.max(err[8:21])<=.32
    inds=np.union1d(inds,np.r_[0,ends-1,ends[:-1]])
    span=q[inds]
    scope=tuple(roster.index(x)for x in ('f1Link3','f2Link2','f3Link3'))
    assert scope==(11,13,16)
    res=check_shell(transforms(span),arm,span[:,0],scope=scope,resolution=.075,error=err)
    lower=min(r['lower_mm'] for r in res.values())-.32
    best=min((r for r in res.values()if r['upper_mm']is not None),key=lambda r:r['upper_mm'],default=None)
    geo=dict(cad=sha(root/'finish/clear.py'),grouping=sha(root/'finish/path.py'),program=cfg['compiled'][lib],
         primary_mesh=sha(p/'pickup/parameters.json'),n=len(q),indices=len(inds),resolution_mm=.075,
         radius_mm=.32,lower_mm=float(lower),details=res)
    if best and best['upper_mm']<1.5:
        k=int(np.argmin(abs(q[:,0]-best['t'])))
        L=max(0,k-7680);U=min(len(q),k+7681)
        m=mj.MjModel.from_binary_path(str(p/'start/live.mjb'));x=mj.MjData(m);load(m,x,p)
        Q=q[L:U,1:];A,n,links=distance(m,x,Q)
        bounds=bounded(m,x,Q,A[:,:,0])
        geo['near_sample']=dict(start=L,end=U,nearest=k,observed=int(ends.searchsorted(k,side='right')),
               finite_sample_mm=A[:,:,0].min(axis=0).tolist(),conditional=bounds,calls=n,parts=links)
    return geo

def analyze(t,j,last):
    top,doc=loc(t,j,last);d=buffer(top);v='P77'
    a=read(top/'登记.json');p,g,o=paths(a['base'],t)
    assert a['v']==v and a['start']==j and a['last']==last and not a['scored']and not a['from_tray']
    assert a['prototype']['program']==hashlib.sha256(overlay(v,'reframe_open').encode()).hexdigest()
    assert all(sha(p/k)==h for k,h in a['inputs'].items())
    out=read(d/'run.json')
    assert not out['warnings']
    fs=[r for r in lines(d/'trace.csv.forces')if int(r['index'])>=0 and int(r['steps'])>0]
    ends=np.cumsum([int(r['steps'])for r in fs])
    x=raw(d/'2.f64',22);h=raw(d/'thread.f64',18);q=raw(d/'trace.csv.poses',31)
    guard=raw(d/'trace.csv.guard',78)
    assert len(x)==len(h)==len(q) and len(x)>=ends[-1]
    matched={};first=int(a['pre_steps'])
    for name,other,w,r in [('2.f64','',22,1),('thread.f64','m2_steps.f64',18,1),
        ('trace.csv.guard','trajectory.csv.guard',78,32),('trace.csv.sensing','trajectory.csv.sensing',14,32),
        ('trace.csv.poses','trajectory.csv.poses',31,1),('trace.csv.mesh','trajectory.csv.mesh',4,1)]:
        y=raw(d/name,w);k=first//r
        b=reference_rows(a['base'],t,p/'finish'/other if other else g/name,w,k,k+len(y))
        common=int(diff(y,b))
        matched[name]=dict(sha=sha(d/name),native_start=k,same=common,size=len(y),original=len(b))
    start=0;motion=[]
    for r,end in zip(fs,ends):
        end=int(end)
        H=h[start:end];F=x[start:end]
        A=q[start:end:32]
        motion.append(dict(j=int(r['index']),mode=int(r['act']),steps=end-start,begin=start,end=end,
           peak_N=F[:,[19,13,7]].max(0).tolist(),max_tooth_N=float(H[:,9].max()),max_stop_N=float(H[:,10].max()),
           start_depth_mm=float(r['depth0']),end_depth_mm=float(r['depth1']),advance_mm=float(r['depth1'])-float(r['depth0']),
           ring_deg=float(np.degrees(float(r['spin1'])-float(r['spin0']))),
           positive_grip_steps=int(np.any(F[:,[16,10,4]]>0,axis=1).sum()),max_any_finger_N=float(F[:,[19,13,7]].max())))
        start=end
    different=matched['trace.csv.poses']['same']
    first_change=int(ends.searchsorted(different,side='right'))
    transition=motion[first_change] if first_change<len(motion) else None
    release=[r for r in lines(d/'trace.csv.regrasp')if int(r['release'])]
    final=int(fs[-1]['index'])
    tail=dict(allowed=bool(release),last=final,check3=False)
    if final>=400 and len(h)>=23040:
        hh=h[-23040:];ff=x[-23040:]
        tail.update(min_stop_N=float(hh[:,10].min()),min_tooth_N=float(hh[:,9].min()),min_pairs=int(hh[:,13].min()),
            min_seal_N=float(hh[:,14].min()),touch_steps=int(np.any(ff[:,[16,10,4,21,15,9]],axis=1).sum()))
        tail['check3']=bool(release and tail['min_stop_N']>0 and tail['min_tooth_N']>0 and
                    tail['min_pairs']==128 and tail['min_seal_N']>0 and tail['touch_steps']==0)
    H=x[:,[19,13,7]];avg=np.cumsum(np.vstack([np.zeros(3),H]),axis=0)
    c=(avg[768:]-avg[:-768])/768
    item=dict(v=v,t=t,prototype=sha(top/'登记.json'),registered=a,reader=sha(Path(__file__)),result=out['decision'],
          official=False,scored=False,signals=matched,first_change=transition,steps=len(x),events=lines(d/'trace.csv.events'),
          plate_steps=int(np.any(x[:,[21,15,9]]>0.,axis=1).sum()),peak_N=H.max(0).tolist(),peak100_N=c.max(0).tolist(),
          stage=motion,last=tail,warnings=out['warnings'])
    print(t,len(x),'first different pose',transition and transition['j'],'touches',transition and transition['positive_grip_steps'],
                'alarms',len(item['events']),'peak',np.round(H.max(0),3),'check',tail,flush=True)
    if len(q)==ends[-1]:
        item['geometry']=shell(v,t,d,q,ends)
        print('min conservative',item['geometry']['lower_mm'],flush=True)
    write(doc,json.loads(json.dumps(item,allow_nan=False,default=lambda b:b.item())))
    for r in motion:
        if r['mode']==6:print('drive',r['j'],round(r['ring_deg'],3),round(r['advance_mm'],4),round(r['max_any_finger_N'],3))
if __name__=='__main__':assert __debug__;analyze(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
