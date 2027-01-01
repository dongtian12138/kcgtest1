"""Exact piecewise work tests and a compiled Python/C++ cross-check."""
from 生成接触 import *
import ctypes as c,subprocess
def quad_path(law,m):
    # Union of the axis table and all mapped breakpoints of both return curves.
    parts=[law.D[law.D<m],[m]]
    wr,r=law._weights(m)
    for j,w in wr:
        if w==0.:continue
        for a,b,y,z in ((law.start,r,law.start,law.R[j]),(r,m,law.R[j],law.M[j])):
            if a>=b or y>=z:continue
            v=law.D[(law.D>=y)&(law.D<=z)]
            parts.append(a+(v-y)*(b-a)/(z-y))
            parts.append([a,b])
    x=np.unique(np.concatenate(parts))
    x=x[(x>=law.start)&(x<=m)]
    q=law.branch(x,m)
    f=np.interp(x,law.D,law.L)
    residual=f-q
    d=np.diff(x)
    load=trapz(f,x)
    W=(load-np.r_[np.cumsum((.5*(q[1:]+q[:-1])*d)[::-1])[::-1],0.])*n
    f0=x<=law.D[np.flatnonzero(law.L>0)[0]-1]
    j=np.unique(np.array([0,len(x)//3,len(x)//2,len(x)-1]))
    ell=max(abs(W[k]-n*law.work(x[k],m)) for k in j)
    return [m,float(W[0]),float(law.cycle(m)*n),float(min(W)),float(min(residual)*n),
            float(trapz(np.minimum(residual,0.),x)*n),float(np.min(q[f0])*n),float(ell)]
def compiler(v):
    src=build/('api_'+v+'.cpp')
    src.write_text('''#include "lip10_'''+v+'''.hpp"
extern "C" void query(double D,double old,double *out){
    auto p=lip10::'''+v+'''::model.trial(D,old);
    out[0]=p.force;out[1]=p.tangent;out[2]=p.peak;out[3]=lip10::'''+v+'''::model.work(D,old);
}
''')
    lib=src.with_suffix('.so')
    subprocess.run(['g++','-std=c++17','-fPIC','-shared','-O2','-ffp-contract=off','-I',str(out),str(src),'-o',str(lib)],check=True)
    fn=c.CDLL(str(lib)).query
    fn.argtypes=[c.c_double,c.c_double,c.c_void_p];fn.restype=None
    return fn
def check(v):
    law=Contact.open(v)
    f=np.loadtxt(data/('lip_'+v+'.csv'),delimiter=',',skiprows=1)
    full_error=float(max(abs(law.branch(f[:,0],law.end)-f[:,3]))*n)
    assert full_error<1.e-8
    # In each M interval, both lengths and both interpolation weights are
    # affine in M. Cycle work is quadratic, so also test the internal vertex.
    scan=list(np.linspace(law.start,law.end,401)[1:])
    tests=[]
    for a,b in zip(law.M[:-1],law.M[1:]):
        low,mid,high=(n*law.cycle(x)for x in (a,.5*(a+b),b))
        A=2.*(low-2*mid+high);B=high-low-A
        u=-B/(2*A) if abs(A)>1.e-15 else -1.
        x=[(a,low),(b,high)]
        if 0.<u<1.:
            p=(1-u)*a+u*b
            x.append((p,n*law.cycle(p)))
            scan.append(p)
        tests.append(dict(start_mm=a,end_mm=b,min_work_Nmm=min(w for m,w in x),max_work_Nmm=max(w for m,w in x)))
        scan.append(b)
    z=np.asarray([quad_path(law,d)for d in sorted(set(scan))])
    np.savetxt(result/('回线功_'+v+'.csv'),z,comments='',delimiter=',',fmt='%.12g',
      header='turn_mm,integrated_work_Nmm,analytic_work_Nmm,min_path_work_Nmm,min_signed_deficit_N,negative_deficit_area_Nmm,precontact_min_N,ledger_error_Nmm')
    assert np.max(abs(z[:,1]-z[:,2]))<1.e-7 and z[:,-1].max()<1.e-7
    # Include nested returns and repeated crossings. Rejected trial steps are
    # explicitly left uncommitted. Start fresh on every independent stroke.
    seed=20261231;g=np.random.default_rng(seed);fn=compiler(v)
    max_err=np.zeros(4);nt=0;ans=np.zeros(4);nested=0.
    for m in np.r_[law.M,g.uniform(law.start,law.end,48)]:
        old=0.
        seq=np.r_[np.linspace(law.start-.01,m,71),m,g.uniform(law.start,m,128),m,np.linspace(m,law.start-.01,99)]
        for x in seq:
            a=(*law.trial(x,old),law.work(x,old))
            fn(x,old,ans.ctypes.data)
            max_err=np.maximum(max_err,abs(a-ans))
            if nt%7 or x<=law.start:old=a[2]
            nt+=1
        assert old==0.
        if m>law.start:
            x=np.linspace(law.start+.10*(m-law.start),law.start+.85*(m-law.start),133)
            u=np.r_[x,x[-2::-1]]
            nested=max(nested,abs(trapz(law.branch(u,m),u)*n))
    assert max(max_err)<1.e-7
    meta=dict(tag=v,samples=len(law.M),full_return_max_error_N=full_error,
          max_work_error_Nmm=float(np.max(abs(z[:,1]-z[:,2]))),min_since_reset_Nmm=float(min(z[:,3])),
          min_signed_deficit_N=float(min(z[:,4])),min_negative_area_Nmm=float(min(z[:,5])),
          minimum_precontact_force_N=float(min(z[:,6])),max_ledger_error_Nmm=float(max(z[:,7])),
          exact_min_full_cycle_Nmm=min(k['min_work_Nmm']for k in tests),nested_work_Nmm=float(nested),
          intervals=tests,seed=seed,n_cpp_tests=nt,max_cpp_abs_difference=max_err.tolist())
    print(v,{k:val for k,val in meta.items()if k!='intervals'})
    dump(result/('复核_'+v+'.json'),meta)
if __name__=='__main__':
    for v in sys.argv[1:]or ['empty','socket']:check(v)
