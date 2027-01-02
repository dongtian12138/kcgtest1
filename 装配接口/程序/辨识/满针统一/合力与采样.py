"""Before and after each peak, inspect the existing force and digital
clocks. An absent normal load is not evidence of geometric separation.
No signal here is read during a simulation or used in a score."""
from 进度 import *
from 封存 import sample
def profile(v,t):
    p,g,o=paths(v,t);r=read(o/'指力口径.json');z=read(o/'整程.json')
    assert z['record']==sha(p/'result.json') and r['order']==['F1','F2','F3']
    f=sample(v,t,'监测/2.f64',22)
    b=sample(v,t,'主试/finish/trajectory.csv.guard',78)
    assert hashlib.sha256(memoryview(f)).hexdigest()==r['channels']['finish']['digest']
    assert hashlib.sha256(memoryview(b)).hexdigest()==read(p/'manifest.json')['finish/trajectory.csv.guard']
    assert len(f)==z['steps_7680'] and np.max(np.abs(f[:,1]*7680.-1.))<1.e-8
    assert np.array_equal(b[:,0],np.arange(32,len(f)+1,32))
    commands=lines(p/'finish/trajectory.csv.forces')
    phases=[h for h in commands if int(h['index'])>=0]
    ends=np.cumsum([int(i['steps'])for i in phases])
    assert ends[-1]==len(f)
    x=f[:,[19,13,7]]
    force_digests=[]
    for k in range(3):
        a=x[:,k];mask=a>30.
        e=np.flatnonzero(np.diff(mask.astype('i1'),prepend=0,append=0))
        starts=e[::2];stops=e[1::2];lens=stops-starts
        assert sum(lens)==int(mask.sum())
        # An episode covers physical steps [start+1,stop], inclusive.
        # An acquisition time is not a measured instantaneous resultant.
        tick=(starts//32+1)*32
        unsampled=tick>stops
        i=int(a.argmax());j=int(np.searchsorted(ends,i,side='right'))
        tau=i//32-1
        assert tau>=0 and int(b[tau,0])<=i and i+1-int(b[tau,0])<=32
        a0=max(0,i-31);a1=min(len(x),i+1)
        rr=np.flatnonzero((starts<=i)&(stops>i))
        win=int(lens[rr[0]])if len(rr)else 0
        zero=(f[a0:a1,[16,10,4]]==0)
        last_zero=[int(np.flatnonzero(y)[-1]+a0-i) if y.any()else None for y in zero.T]
        assert abs(a[i]-r['maximum_N']['resultant'][k])<1.e-5 or r['phase']['resultant'][k]!='finish'
        q=b[tau];w=b[tau+1:tau+25]
        force_digests.append(dict(digit=k+1,peak_N=float(a[i]),at_s=float(f[i,0]),
            physical_step=i+1,action=int(phases[j]['index']),mode=int(phases[j]['act']),
            triple_N=x[i].tolist(),triple_torque_Nm=(.001*f[i,[20,14,8]]).tolist(),
            simultaneous_total_Nm=float(.001*f[i,[20,14,8]].sum()),zero_offsets_in_last_32=last_zero,
            last_prior_step=int(q[0]),prior_risk_N=q[[60,59,58]].tolist(),
            following_24_risk_peak_N=w[:,[60,59,58]].max(0).tolist() if len(w) else [],
            intervals=int(len(lens)),sum_over_ms=1000.*int(lens.sum())/7680.,longest_ms=1000.*int(lens.max(initial=0))/7680.,
            at_peak_over_ms=1000.*win/7680.,between_ticks=int(sum(unsampled)),
            no_tick_over_ms=1000.*int(lens[unsampled].sum())/7680.,
            subpacket_ms=1000.*int(lens[lens<32].sum())/7680.))
    out=dict(v=v,t=t,source=sha(o/'指力口径.json'),script=sha(Path(__file__)),scored=False,
              phase='finish',sensor_interval_ms=1000./240,diagnostic_N=30.,digits=force_digests)
    write(o/'合力采样对照.json',out)
    peak=max(force_digests,key=lambda a:a['peak_N'])
    print(v,t,peak['digit'],round(peak['peak_N'],3),peak['action'],round(peak['prior_risk_N'][peak['digit']-1],2),
          round(peak['at_peak_over_ms'],3),peak['zero_offsets_in_last_32'],
          round(sum(q['sum_over_ms']for q in force_digests),2),round(sum(q['no_tick_over_ms']for q in force_digests),2))
if __name__=='__main__':
    assert __debug__
    for key in sys.argv[1:]:profile(*key.split('/'))
