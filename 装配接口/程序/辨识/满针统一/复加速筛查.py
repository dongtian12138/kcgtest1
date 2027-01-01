"""Counterfactual timing screen only. Estimate which transfer holds
could change a command in earlier traces. No actuation or endorsement."""
from 进度 import *
from 封存 import reference_rows
def scan(v,t,upto=None):
    p,_,_=paths(v,t);source=p/'finish';csv=source/'trajectory.csv'
    rows=lines(csv.with_suffix('.csv.forces'))
    act=read(source/'request.json')['actions']
    b=np.array([int(x['steps'])for x in rows if int(x['index'])>=0]).cumsum()
    n=b[-1]//32 if upto is None else b[upto]//32
    x=reference_rows(v,t,csv.with_suffix('.csv.guard'),78,0,n)
    y=reference_rows(v,t,csv.with_suffix('.csv.allocation'),24,0,n)
    assert np.array_equal(x[:,:2],y[:,:2])
    # Use only one-turn packets. A first commanded motion may be absent
    # on the sensor side during a stiffness probe or before actual drive.
    turns=sorted(set(x[(x[:,2]==6)&(y[:,21]>0.),1].astype(int)))
    result=[]
    for j in turns:
        if act[j][2]<=0:continue
        where=np.flatnonzero(x[:,1]==j)
        previous=np.flatnonzero((x[:,1]<j)&(x[:,2]==6));repeated=bool(len(previous)and y[previous[-1],21]>0.)
        rim=[k for k in lines(csv.with_suffix('.csv.datum'))if int(k['index'])<j][-1]
        if not repeated and float(rim['advance'])<14.605-7.85:continue
        zero=x[np.flatnonzero((x[:,1]<j)&(x[:,5]>0))[-1],1]
        ref=x[(x[:,1]==zero)&(x[:,5]>0),36]
        sigma=max(5.,ref.std(ddof=1))
        f=x[where,36];a=f+10.8*(f-x[where-1,36])
        fast=np.maximum(a[5:]-3*sigma,np.lib.stride_tricks.sliding_window_view(a,6).mean(axis=1))
        rise=fast-f[5:]-3*sigma
        w=x[where];raw=w[:,13:16]-w[:,16:19];db=(raw[1:]+raw[:-1])*.5
        band=y[where,19];swing=np.minimum(db.max(axis=1),-db.min(axis=1))
        rate=np.clip(2.-swing[4:]/band[5:],0,1)
        ret=1.;events=[]
        for i,r0 in enumerate(rate):
            ret=min(r0,ret)if rise[i]>0 else r0
            if ret<r0:
                k=i+5;events.append(dict(step=int(w[k,0]),age=w[k,3],room=r0,held=ret,
                 lag_Nmm=rise[i],increase_Nmm=a[k]-f[k],
                 excess_N=float(w[max(0,k-1),58:61].max()),filtered_Nm=float(f[k]/1000.),
                 previous_100_Nm=float(f[max(0,k-24):k].mean()/1000)))
        if events:
            z=events[0];result.append(dict(j=int(j),ticks=len(events),first=z,
             min_fraction=min(q['held']for q in events),high_lag_Nmm=max(q['lag_Nmm']for q in events),
             high_risk_N=max(q['excess_N']for q in events)))
    print(v,t,[(r['j'],r['ticks'],round(r['first']['age'],3),round(r['first']['filtered_Nm'],2),round(r['high_lag_Nmm']),round(r['high_risk_N'],1))for r in result],flush=True)
    return dict(version=v,t=t,phases=turns and list(map(int,turns)),analyzed=int(n),
         input=hashlib.sha256(x.tobytes()).hexdigest(),probes=result)
def run():
    rows=[scan('P73','C_L07',193)]
    for t in [1,3,5,9,11,13,17,19]:
        rows.append(scan({3:'P72',9:'P70',11:'P70',19:'P72'}.get(t,'P69'),f'C_L{t:02}'))
    write(O/'P73/接触转移筛查.json',dict(graded=False,script=sha(Path(__file__)),sample=rows))
if __name__=='__main__':assert __debug__;run()
