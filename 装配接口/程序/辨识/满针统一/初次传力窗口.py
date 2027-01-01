"""Data-dependent activation analysis, with uncertainty in real channels.
Flags mean that a speed limit was affected, not that the trajectory must
change or that an earlier motion could be reused as a successful run."""
from 进度 import *
from 试段 import control
from 封存 import reference_rows
def screens(entry):
    v,t,n=entry['version'],entry['t'],entry['analyzed']
    p,g,o=paths(v,t);base=p/'finish'
    x=reference_rows(v,t,base/'trajectory.csv.guard',78,0,n)
    y=reference_rows(v,t,base/'trajectory.csv.allocation',24,0,n)
    assert len(x)==len(y)==n and hashlib.sha256(x.tobytes()).hexdigest()==entry['input']
    z=[]
    for r in entry['probes']:
        j=int(r['j']);idx=np.flatnonzero(x[:,1]==j);rows=x[idx]
        ref=x[(x[:,1]==x[np.flatnonzero((x[:,1]<j)&(x[:,5]>0))[-1],1])&(x[:,5]>0),36]
        sigma=max(5.,ref.std(ddof=1));service=550.+3.*sigma
        fast=rows[:,36]+10.8*(rows[:,36]-x[idx-1,36])
        high=np.maximum.accumulate(np.lib.stride_tricks.sliding_window_view(rows[:,36]-ref.mean(),24).mean(axis=1))
        maximum=np.r_[np.zeros(23),high]
        load=rows[:,13:16]-rows[:,16:19]
        accel=(load[1:]+load[:-1])*.5
        swing=np.minimum(accel.max(axis=1),-accel.min(axis=1))
        rate=np.clip(2.-swing/y[idx[1:],19],0.,1.)
        trigger=np.maximum(fast[5:]-3.*sigma,np.lib.stride_tricks.sliding_window_view(fast,6).mean(axis=1))>rows[5:,36]+3.*sigma
        def count(early):
            last=1.;hits=[]
            for k,current in enumerate(rate[4:]):
                i=k+5
                allowed=not early or maximum[i]<service
                last=min(last,current) if allowed and trigger[k] else current
                if last<current:hits.append([int(rows[i,0]),rows[i,3],maximum[i]/1000.,current,last])
            return hits
        a,b=count(False),count(True)
        assert len(a)==r['ticks']and a[0][0]==r['first']['step']
        z.append(dict(t=t,action=j,ref_Nm=service/1000.,unrestricted=len(a),before_load=len(b),first_unrestricted=a[0],
                     first_early=b[0]if b else None,last_early=b[-1]if b else None))
        print(t,j,len(a),len(b),round(a[0][2],3))
    return z
def run():
    file=O/'P73/接触转移筛查.json'
    values=[e for entry in read(file)['sample'] for e in screens(entry)]
    modes={name:hashlib.sha256(control('P73',name).encode()).hexdigest()for name in ('retain_room','purchase_ramp')}
    write(O/'P73/初次传力窗口.json',dict(score=False,reader=sha(Path(__file__)),source=sha(file),programs=modes,data=values))
if __name__=='__main__':assert __debug__;run()
