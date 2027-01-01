"""Sensor-only replay of the proposed onset rule. The contact path
is held fixed, and perturbations are bounded stress offsets. These tests
are not independent closed-loop runs and imply no success probability."""
from 进度 import *
from 封存 import reference_rows
from 试段 import control
def check(a,j):
    f=a[:,31:37];off=f[a[:,5]==1]
    assert len(off)>=20
    f0,m0=off[:,2].mean(),off[:,5].mean()
    sf=max(.05,off[:,2].std(ddof=1));sm=max(5.,off[:,5].std(ddof=1))
    raw=f[1:,5]+10.8*np.diff(f[:,5])
    y=a[1:,1]==j
    rows=a[1:][y];g=f[1:][y]
    z=g[:,2];M=raw[y]
    noise=3*math.hypot(sm,sm)
    bend=np.hypot(g[:,3],g[:,4])-23.6*np.maximum(z,0.)
    on=(M-m0>23.6*np.maximum(3.,z-f0)+noise)&(z-f0>3.*sf)&(bend>noise)
    hits=np.where(np.lib.stride_tricks.sliding_window_view(on,6).all(axis=1))[0]+5
    pre=new=None
    if len(hits):pre=int(rows[hits[0],0])
    for i in hits:
        first=i-5
        while first>0 and on[first-1]:first-=1
        if M[i]-M[first]>noise:
            new=int(rows[i,0]);break
    return pre,new

def run():
    src=O/'P73/偏载离线扫描.json';q=read(src);targets=[]
    for source in q['sources']:
        t,v=source['t'],source['v'];p=paths(v,t)[0]
        phases=lines(p/'finish/trajectory.csv.forces')
        end=max(e['stroke']for e in source['events'])
        n=sum(int(x['steps'])for x in phases if 0<=int(x['index'])<=end)//32
        if not any(x['index']==str(end)for x in phases):n=read(paths(v,t)[2]/'求解中止.json')['load_count']//32
        s=reference_rows(v,t,p/'finish/trajectory.csv.guard',78,0,n)
        for r in source['events']:
            j=r['stroke'];a=s[s[:,1]<=j];zero=np.flatnonzero((a[:,5]>0)&(a[:,1]<j))
            a=a[a[:,1]>=a[zero[-1],1]];mask=a[:,1]==j
            previous={(e['force'],e['moment']):e['step']for e in r['events']}
            rec=[]
            for gap in (-.15,0.,.15):
                for roll in (-15.,0.,15.):
                    b=a.copy();lag=1.-(.045/(.045+1./240.))**np.arange(1,np.count_nonzero(mask)+1)
                    b[mask,33]+=gap*lag;b[mask,36]+=roll*lag
                    old,new=check(b,j)
                    assert old==previous.get((gap,roll))
                    rec.append(dict(force_N=gap,moment_Nmm=roll,before=old,after=new))
            nominal=rec[4];assert nominal['before']==nominal['after']
            targets.append(dict(v=v,t=t,action=j,checks=rec))
            print(t,j,sum(e['before'] is not None for e in rec),sum(e['after'] is not None for e in rec),nominal['after'])
    def code(mode):
        src={control(v,mode) for v in ('P69','P70','P72','P73')};assert len(src)==1
        return hashlib.sha256(src.pop().encode()).hexdigest()
    assert q['controller']==code('guided_feed')
    write(O/'P73/起扣增矩筛查.json',dict(formal=False,score=False,source=sha(Path(__file__)),reference=sha(src),
        before=q['controller'],after=code('rising_feed'),drift=targets))
if __name__=='__main__':assert __debug__;run()
