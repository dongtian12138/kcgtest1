"""Isolate positive command changes within a recorded guard-triggering
turn. Verify the historical signals up to the actual first intervention."""
from 同握反证 import *
def compare(u,v,name,ident):
    plan=OUT/'同握反证'/v/name/(ident+'_登记.json')
    tag=read(plan)['selection'];t=tag['tag'];j=tag['stage'];a=tag['offset']
    base=u/v/'新策略/联试整程/整程'/t
    act=root(u,v)/name/ident/'记录'
    assert sha(base/'manifest.json')==read(BASE.parent/v/'地面/整程'/(t+'.json'))['receipt']['trial_manifest']
    assert sha(base/'finish'/('trajectory.csv.at_'+str(j)))==tag['station']
    g=raw(base/'finish/trajectory.csv.guard',78);h=raw(act/'trace.csv.guard',78)
    i=int(np.searchsorted(g[:,0],h[0,0]));q=g[i:i+len(h)]
    b=int(np.where((q[:,64:67]!=h[:,64:67]).any(1))[0][0])
    assert np.array_equal(q[:b],h[:b])and np.array_equal(q[b,:43],h[b,:43])
    assert np.all(h[b,64:67]<=q[b,64:67])and np.any(h[b,64:67]<q[b,64:67])
    p0=raw(base.with_name(t+'-meter')/'2.f64',22);p1=raw(act/'2.f64',22)
    left=p0[a:a+len(p1)];assert abs(left[0,0]-p1[0,0])<1.e-8
    k=int(np.where((left!=p1).any(1))[0][0])
    assert k>=32*b-1 and abs(left[k-1,0]-p1[k-1,0])<1.e-8
    stage=table(base/'finish/trajectory.csv.forces')
    # Each branch is complete through opening. Stop time is responsive
    # to the load; the time following the alarm need not be the same.
    lim=sum(int(x['steps'])for x in stage if 0<=int(x['index'])<=j+5)
    stage1=table(act/'trace.csv.forces')
    assert len(p1)==sum(int(x['steps'])for x in stage1 if j<=int(x['index'])<=j+5)
    assert [int(a['index'])for a in stage1]==list(range(j,j+6))
    assert k<lim-a and k<len(p1)
    left=p0[a:lim]
    def compute(x):
        return dict(steps=len(x),max_N=x[:,[19,13,7]].max(0).tolist(),mean100_N=[worst(x[:,i],100)[0]for i in [19,13,7]],
            over30_ms=float((x[:,[19,13,7]].max(1)>30.).sum()/7.68),finger_stream=digest(x))
    orig=[a for a in table(base/'finish/trajectory.csv.events')if j<=int(a['index'])<=j+5]
    new=table(act/'trace.csv.events')
    z=dict(source=sha(plan),processor=sha(Path(__file__)),before=compute(left),after=compute(p1),original_events=orig,events=new,
         changed_step=int(q[b,0]),physical_prefix=k,same_input=b+1,same_guard=digest(q[:b]),same_prefix=digest(left[:k]),
         original=sha(base/'manifest.json'),probe=sha(act/'receipt.json'),whole=False)
    write(plan.parent/(ident+'_加力核验.json'),z)
    print(t,b,k,max(z['before']['max_N']),max(z['after']['max_N']),len(orig),len(new))
if __name__=='__main__':assert __debug__;compare(Path(sys.argv[1]),*sys.argv[2:5])
