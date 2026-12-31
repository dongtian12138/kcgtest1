"""Check a paired counterfactual against zero-copy slices of original data."""
from pathlib import Path
import sys,hashlib,csv
import numpy as np
from 比对实参 import report,read,sha,write
from 指令与驱动 import raw,table
def digest(x):
    return hashlib.sha256(x.view(np.uint8)).hexdigest()
def window(y):
    a=np.vstack((np.zeros((1,3)),np.cumsum(y,axis=0)))
    return ((a[768:]-a[:-768])/768.).max(0).tolist()
def stats(dst,at):
    log=dst/'记录';r=read(log/'run.json');assert r['warnings']==[]
    m=raw(log/'2.f64',22);p=raw(log/'thread.f64',18);g=raw(log/'trace.csv.guard',78)
    stages=table(log/'trace.csv.forces');i=0;rows=[]
    assert at==int(stages[0]['index'])
    assert len(m)==len(p)
    for a in stages:
        j=int(a['index']);n=int(a['steps'])
        if j<0 or not n:continue
        d=m[i:i+n];h=p[i:i+n];i+=n;k=g[g[:,1]==j]
        if not len(k):continue
        y=d[:,[19,13,7]]
        rows.append(dict(index=j,mode=int(a['act']),steps=n,peak_N=y.max(0).tolist(),risk_N=k[:,58:61][:,::-1].max(0).tolist(),
              delta_mrad=((k[-1,64:67]-k[0,19:22])[::-1]*1000).tolist(),physical_mm=float(h[-1,16]),
              stop_range_N=[float(h[:,10].min()),float(h[:,10].max())],end_N=float(h[-1,10])))
    assert i==len(m)
    x=m[:,[19,13,7]]
    z=table(log/'trace.csv.regrasp');evt=table(log/'trace.csv.events')
    return dict(steps=i,run=sha(log/'run.json'),receipt=sha(log/'receipt.json'),trace=sha(log/'2.f64'),grip=sha(log/'trace.csv.guard'),thread=sha(log/'thread.f64'),
         peak_N=x.max(0).tolist(),peak_100ms_N=window(x),any_over30_s=float((x.max(1)>30.).sum()/7680.),
         peak_flange=float(m[:,[21,15,9]].max()),events=evt,proof=z,authorized=any(x['release']=='1'for x in z),
         stages=rows,departure=table(log/'trace.csv.departure')if(log/'trace.csv.departure').exists()else [],code=r['code'])
def verify(U,v,tag,extra):
    home=U/'同握'/v/tag;folder=report/v/'同握'/tag;q=read(folder/'登记.json')
    pre=home/'replay/记录';prior=U/v/'新策略/联试整程/整程'/tag
    assert q['manifest']==sha(prior/'manifest.json');at=q['station']
    stages=table(prior/'finish/trajectory.csv.forces')
    start=sum(int(a['steps'])for a in stages if 0<=int(a['index'])<at)
    measures=[('thread.f64','finish/m2_steps.f64',18,1),('trace.csv.poses','finish/trajectory.csv.poses',31,1),
        ('trace.csv.mesh','finish/trajectory.csv.mesh',4,1),('trace.csv.guard','finish/trajectory.csv.guard',78,32),
        ('trace.csv.sensing','finish/trajectory.csv.sensing',14,32),
        ('2.f64','2.f64',22,1),('bearing.f64','bearing.f64',9,1),('pressure.f64','pressure.f64',12,1)]
    common={}
    for name,priorname,w,stride in measures:
        master=prior/priorname if '/'in priorname else prior.with_name(tag+'-meter')/priorname
        trace=raw(pre/name,w)
        skip=round(float(stages[0]['t0'])*1920)if name == 'bearing.f64' else 0
        orig=raw(master,w)[start//stride+skip:]
        assert len(trace)==len(orig)and digest(trace)==digest(orig),(name,len(trace),len(orig))
        common[name]=dict(steps=len(trace),sha=digest(trace))
    assert table(pre/'trace.csv.events')==table(prior/'finish/trajectory.csv.events')
    assert table(pre/'trace.csv.regrasp')==table(prior/'finish/trajectory.csv.regrasp')[-1:]
    kinds=['replay']+(['traction'] if 'traction' in q['paths']else [])+(['continuous']if extra else [])
    trials={k:stats(home/k,at)for k in kinds}
    transitions=[]
    for x,y in zip(kinds,kinds[1:]):
        a=home/x/'记录';b=home/y/'记录';g=raw(a/'trace.csv.guard',78);h=raw(b/'trace.csv.guard',78)
        n=min(len(g),len(h))
        first=int(np.flatnonzero(np.any(g[:n,64:67]!=h[:n,64:67],axis=1))[0])
        assert np.array_equal(g[:first+1,:43],h[:first+1,:43])
        count=int(g[first,0])-start
        assert count>=0
        if x=='traction':assert int(g[first,1])==at+1
        equal={}
        for name,priorname,w,stride in measures:
            if stride!=1:continue
            ga=raw(a/name,w);gb=raw(b/name,w)
            # A control packet delivered at step S can first change step S.
            k=max(0,count-1)
            assert digest(ga[:k])==digest(gb[:k]),(name,count)
            equal[name]=digest(ga[:k])
        transitions.append(dict(pair=[x,y],first_different_command_step=int(g[first,0]),action=int(g[first,1]),
           before=max(0,count-1),same_outputs=equal,identical_inputs=first+1,command_delta_rad=(h[first,64:67]-g[first,64:67])[::-1].tolist()))
    z=dict(version=v,case=tag,station=at,source=sha(folder/'登记.json'),station_start=start,common=common,trials=trials,
        matched_prefixes=transitions,analysis=sha(Path(__file__)),scored=False,counts_as_assembly=False)
    if extra and 'traction'in q['paths']:z.update(another=sha(folder/'停顿登记.json'))
    write(folder/'同起点记录.json',z)
    print(v,tag,'exact',common['2.f64']['steps'],'through',[(s['action'],s['before'])for s in transitions])
    for k,t in trials.items():
        print(k,t['steps'],np.round(t['peak_N'],3),np.round(t['peak_100ms_N'],3),round(t['any_over30_s'],4),
          [(w['index'],w['event'])for w in t['events']],t['authorized'],round(t['stages'][-1]['end_N'],3))
if __name__=='__main__':assert __debug__;verify(Path(sys.argv[1]),*sys.argv[2:4],extra='--all'in sys.argv)
