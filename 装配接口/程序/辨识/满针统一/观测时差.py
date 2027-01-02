"""Causal pressure-diagnostic comparison. No changes to any simulation.
At each decision packet evaluate the ensuing, disjoint 32-step peak.
Every predictor uses only already recorded digital sensor inputs."""
from 进度 import *
from 封存 import sample
import tempfile,ctypes

def reader(v):
    path=HERE/'观测时差.cpp';src=cmodel(v)/'control/wrench.hpp'
    assert sha(src)==spec(v)['assembly']['control/wrench.hpp']
    driver=(cmodel(v)/'finish/continuous.cpp').read_text()
    assert 'low[j]+=dt/(.045+dt)*(f[j]-bias[j]-low[j])'in driver
    with tempfile.TemporaryDirectory(dir=D)as name:
        output=Path(name)/'clock.so'
        sp.run(['g++','-O3','-std=c++17','-ffp-contract=off','-march=native','-fPIC','-shared','-I'+str(src.parent),path,'-o',output],check=True)
        lib=ctypes.CDLL(str(output))
    ptr=np.ctypeslib.ndpointer('float64',flags='C_CONTIGUOUS')
    lib.observe.argtypes=[ptr,ctypes.c_int,ptr];lib.observe.restype=ctypes.c_int
    return lib

def measure(v,t,lib):
    p,g,o=paths(v,t)
    z=read(o/'合力采样对照.json')
    q=sample(v,t,'主试/finish/trajectory.csv.guard',78)
    assert hashlib.sha256(q.tobytes()).hexdigest()==read(p/'manifest.json')['finish/trajectory.csv.guard']
    inputs=np.ascontiguousarray(q[:,:43])
    n=len(q)
    assert np.array_equal(inputs[:,0],np.arange(1,n+1)*32.)
    out=np.empty((n,12))
    assert lib.observe(inputs,n,out)==0 and np.isfinite(out).all()
    err=abs(q[:,58:61]-out[:,:3])
    error=float(err.max())
    print(v,t,'replay',n,error,np.unravel_index(err.argmax(),err.shape))
    assert error<1.e-8
    f=sample(v,t,'监测/2.f64',22)
    assert len(f)//32==n and hashlib.sha256(memoryview(f)).hexdigest()==read(o/'指力口径.json')['channels']['finish']['digest']
    actual=f[32:32*n,[7,13,19]].reshape(-1,32,3).max(1)
    assert len(actual)==n-1
    # Sampling before each future interval, not a state after the peak.
    options=['current','faster_common','faster_wrench']
    top=np.unravel_index(actual.argmax(),actual.shape)
    peak=max(z['digits'],key=lambda x:x['peak_N'])
    assert top[0]==peak['last_prior_step']//32-1 and 3-top[1]==peak['digit']
    assert abs(actual[top]-peak['peak_N'])<1.e-10
    rows=[]
    for i,k in enumerate(options):
        b=out[:-1,3*i:3*i+3]
        contact=actual>=15.
        hi=actual>30.
        mark=b>30.
        e=b[contact]-actual[contact]
        ne=b[hi]-actual[hi]
        r=dict(name=k,exposures_over_30=int(hi.sum()),flagged=int(mark.sum()),both=int((hi&mark).sum()),
               false_flags=int((~hi&mark).sum()),contact_count=int(contact.sum()),mae=float(np.mean(abs(e))),
               peak_sample_estimate=float(b[top]),peak_error=float(b[top]-actual[top]),
               peak_mae=float(np.mean(abs(ne)))if ne.size else None,
               under_by_3=int((ne<-3.).sum()))
        rows.append(r)
        print(k,round(r['peak_sample_estimate'],2),round(r['mae'],3),r['both'],r['false_flags'],r['exposures_over_30'],r['under_by_3'])
    write(o/'观测时差.json',dict(v=v,t=t,from_input=sha(o/'合力采样对照.json'),packets=n,matched_risk_max_abs_N=error,
        clock='240 Hz packets compared to next 32 steps at 7680 Hz',stage='finish',intervention=False,
        ignored_prefix=32,ignored_final=len(f)-n*32,masking_N=15.,high_N=30.,measured_N=float(actual[top]),digit=peak['digit'],
        peak_action=peak['action'],performance=rows,native=sha(cmodel(v)/'control/wrench.hpp'),
        replay=sha(HERE/'观测时差.cpp'),analysis=sha(Path(__file__))))
if __name__=='__main__':
    assert __debug__;v=sys.argv[1];lib=reader(v)
    for t in sys.argv[2:]:measure(v,t,lib)
