"""Secondary diagnostic comparing wrist, bridges, lag and drive.
The estimated margin only changes the motion if the control code elects
to use it. This reader is never imported into the physics or controller.
"""
from 进度 import *
from 起扣复现 import pilot
def observe(v,key,start=None,finish=None):
    f=D/v/key/'记录'
    f0=read(f.parent/'登记.json')
    def get(name,n):return pilot(v,f/name,n)
    g=get('trace.csv.guard',78)
    s=get('trace.csv.sensing',14);r=get('2.f64',22);h=get('thread.f64',18)
    assert np.array_equal(s[:,:2],g[:,:2]) and len(h)==len(r)
    j=193
    if start is None:start=max(0.,g[0,3]-1./240.)
    if finish is None:finish=max(g[:,3])
    valid=(g[:,1]==j)&(g[:,3]>=start)&(g[:,3]<=finish)
    f1=np.flatnonzero(valid);assert len(f1)>12
    times=g[f1,3]
    ms=(g[f1,0]-g[0,0]+32).astype(int)
    assert ms[0]>=32 and ms[-1]<=len(r)
    bridge=g[f1,13:16]-g[f1,16:19]
    grad=np.minimum(bridge.max(1),-bridge.min(1));strong=g[f1,58:61].max(1)
    true=r[ms[0]-32:ms[-1],7:20:6].reshape(len(f1),32,3)[:,:,::-1]
    hot=true.max((1,2))
    run=np.degrees(r[ms-1,3]-r[ms[0]-32,3])
    rate=np.r_[0.,np.diff(-s[f1,10])*240.]
    def spans(mask):
        cut=np.diff(np.r_[0,mask.astype(int),0])
        return [[round(times[i]-1./240.,6),round(times[j-1],6)]for i,j in zip(np.flatnonzero(cut>0),np.flatnonzero(cut<0))]
    data=dict(reader=sha(Path(__file__)),key=key,base=v,station=f0.get('point',f0.get('station')),input=sha(f.parent/'登记.json'),
         guard=hashlib.sha256(memoryview(g)).hexdigest(),begin_s=times[0]-1./240.,end_s=times[-1],
         peak=true.max((0,1)).tolist(),max_risk=strong.max(),body_change=h[ms[-1]-1,16]-h[ms[0]-32,16],net=run[-1],
         transfer=spans(grad>.095),over=spans(hot>=30.),guard_high=spans(strong>30.),
         alerts=lines(f/'trace.csv.events'),scored=False)
    return data
if __name__=='__main__':
    assert __debug__
    paths0=['邻握/exact_15360_27456','邻握/handover_rate_15360_36864','邻握/strain_release_15360_36864']
    results=[]
    for k in paths0:
        o=observe('P56',k);results.append(o)
        print(k,'ending',o['end_s'],'advance',round(o['body_change'],4),'peaks',np.round(o['peak'],2),'risk',round(o['max_risk'],2),'alarm',len(o['alerts']))
    assert len({x['station']for x in results})==1
    write(O/'P56/载荷交替短窗.json',dict(results=results,diagnostic_only=True))
