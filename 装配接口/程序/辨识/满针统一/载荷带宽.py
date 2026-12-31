"""Counterfactual observer check with the recorded 240 Hz packets.
No truth in the feature calculation, no model fitting or online scoring.
Timestamp packet k may only affect steps AFTER its delivery.
"""
from 进度 import *
def observed(g):
    # Original risk already has fast radial observation. Apply the same
    # filter lead as the unloaded axial estimate to both shear components.
    y=g[:,46:52].reshape(-1,2,3)
    r=g[:,58:61]
    head=np.maximum(0.,r**2-(y**2).sum(1))
    dt=1./240.
    lead=np.zeros_like(y)
    for i in range(1,len(g)):
        if g[i,1]==g[i-1,1]:
            lead[i]=(.009*lead[i-1]+(.045-.009)*(y[i]-y[i-1]))/(.009+dt)
    full=np.sqrt(head+((y+lead)**2).sum(1))
    return {'stock':r,'shear':full}
def inspect(v,t,publish=False):
    p,m,o=paths(v,t)
    g=raw(p/'finish/trajectory.csv.guard',78);z=raw(m/'2.f64',22)
    M=min(len(g),len(z)//32-1);g=g[:M]
    assert (np.diff(g[:,0])==32.).all() and g[0,0]==32
    proof=lines(p/'finish/trajectory.csv.datum')
    loaded=[int(k['index'])+3 for k in proof if k['near']=='1']
    obs=observed(g)
    aligned=z[32:(M+1)*32,7:20:6].reshape(M,32,3)
    fmax=aligned.max(1)
    data={}
    for i in loaded:
        j=(g[:,1]==i)&(g[:,2]==6)
        if j.sum()<120:continue
        full=fmax[j];n=len(full)
        stats={}
        for look in [1,6,12]:
            truth=np.lib.stride_tricks.sliding_window_view(full,look,axis=0).max(2).max(1)
            truth=truth[:n-look+1]
            stats[str(look)]={}
            for k,a in obs.items():
                u=a[j].max(1)[:len(truth)]
                hot=truth>30.
                zone=u>=26.2
                bad=truth-u
                above=int((hot&zone).sum())
                stats[str(look)][k]=dict(packets=len(u),hot=int(hot.sum()),warn=int(zone.sum()),joined=above,
                  rms=float(np.sqrt(np.mean(bad**2))),risk_peak=float(u.max()),worst_under=float(bad.max()),
                  missed_peak=float(truth[~zone].max(initial=0.)),extra_s=float(np.maximum(0.,np.minimum(1.,(u-26.2)/3.8)).sum()/240))
        per={}
        for k in range(3):
            z0=int(full[:,k].argmax());left=max(0,z0-11)
            per[str(3-k)]=dict(top=full[z0,k],age=g[j][z0,3],prior45={s:x[j][left:z0+1,k].max() for s,x in obs.items()})
        data[str(i)]=dict(causal=stats,peak=per)
        print(t,i,n,np.round(full.max(0)[::-1],2),*[('warn/hot/linked',k,a['warn'],a['hot'],a['joined'],round(a['rms'],2),round(a['missed_peak'],2))for k,a in stats['6'].items()])
    if publish:
        assert (o/'整程.json').is_file() and sha(p/'finish/trajectory.csv.guard')==read(p/'manifest.json')['finish/trajectory.csv.guard']
        write(o/'双带宽离线诊断.json',dict(controller=read(o/'登记.json')['controller'],stamp=sha(p/'finish/trajectory.csv.guard'),
               monitor=sha(m/'2.f64'),observer=sha(Path(__file__)),in_loop=False,results=data))
    return data
if __name__=='__main__':assert __debug__;inspect(*sys.argv[1:3],'save'in sys.argv)
