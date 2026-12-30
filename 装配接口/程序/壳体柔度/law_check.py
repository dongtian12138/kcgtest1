"""Test the optional rank-one elastic law with imposed, independent normal
compressions. Compare the exact same scalar C++ iteration with a dense
non-negative least squares problem, including contacts of opposite sign.
"""
from pathlib import Path
import numpy as np,ctypes as ct,subprocess as sp,tempfile,argparse,json,csv,hashlib
from scipy.optimize import nnls
here=Path(__file__).resolve().parent;root=here.parents[1]/'验证'
def sha(f):
    with f.open('rb')as fp:return hashlib.file_digest(fp,'sha256').hexdigest()
def compile_iteration(temp):
    t=(here/'series.hpp').read_text()
    code=t[t.index('    struct Axial {'):]
    body='''
#include <algorithm>
#include <cmath>
'''+code+'''
extern "C" int imposed(int n,const double*k,const double*h,const double*beta,double rate,double *f){
    Axial x;
    double stiffness=0.;
    for(int i=0;i<n;i++)stiffness+=k[i]*beta[i]*beta[i]/rate;
    for(int iter=1;iter<=64;iter++){
        double total=0.;
        for(int i=0;i<n;i++){
           f[i]=k[i]*std::max(0.,h[i]-beta[i]*x.x/rate);
           total+=beta[i]*f[i];
        }
        if(std::abs(total-x.x)<1.e-10)return iter;
        x.update(total,stiffness);
    }
    return -1;
}
'''
    lib=temp/'iter.so'
    sp.run(['g++','-std=c++17','-O3','-ffp-contract=off','-shared','-fPIC','-x','c++','-','-o',str(lib)],
           input=body.encode(),check=True)
    go=ct.CDLL(str(lib)).imposed;p=ct.c_void_p
    go.argtypes=[ct.c_int,p,p,p,ct.c_double,p];go.restype=ct.c_int
    return go
def one(go,k,x,b,ks):
    n=len(k);f=np.zeros(n)
    steps=go(n,k.ctypes.data,x.ctypes.data,b.ctypes.data,ks,f.ctypes.data)
    assert steps>0 and np.isfinite(f).all() and np.min(f)>=0.
    # Minimize .5 f'C f - x'f with nonnegative f. L'L=C.
    H=np.diag(1./k)+np.outer(b,b)/ks
    L=np.linalg.cholesky(H).T
    y=np.linalg.solve(L.T,x)
    direct=nnls(L,y,maxiter=50*n)[0]
    err=float(np.max(abs(f-direct)))
    gap=H@f-x
    stationarity=float(np.max(abs(f*np.maximum(-x,0.))))if np.all(b>=0.)else 0.
    work=abs(float(f@gap))
    assert err<1.e-7 and gap.min()>-2.e-10 and work<1.e-7 and stationarity<1.e-9
    return steps,err,work,int(np.sum(f>0))
def audit(out):
    out.mkdir(exist_ok=True,parents=True)
    fit=root/'压力/壳体/两位置拟合.csv';result=[]
    rng=np.random.default_rng(38999)
    with tempfile.TemporaryDirectory()as work:
        go=compile_iteration(Path(work))
        with fit.open(encoding='utf-8-sig')as f:rows=list(csv.DictReader(f))
        for p in rows:
            k0=float(p['site_K_N_mm']);ks=float(p['shell_K_N_mm'])
            for n in (1,3,12,18,27,33,36,48):
                for pattern in ('open','coaxial','uneven','mixed'):
                    for t in range(8):
                        k=np.full(n,k0);b=np.full(n,.86486)
                        if pattern=='coaxial':g=np.full(n,.0002*(t+1))
                        elif pattern=='open':g=-rng.uniform(0,.010,n)
                        else:
                            b=rng.uniform(.01,1.,n)
                            g=rng.uniform(-.003,.005,n)
                            if pattern=='mixed':b*=rng.choice([-1.,1.],n)
                        j,e,w,m=one(go,k,g,b,ks)
                        result.append(dict(model=p['model'],pressure=p['pressure'],points=n,case=pattern,instance=t,
                            steps=j,max_error_N=e,complementary_work_abs_Nmm=w,loaded=m))
    with (out/'受压单边性.csv').open('w',encoding='utf-8-sig')as f:
        tab=csv.DictWriter(f,fieldnames=list(result[0]),lineterminator='\n')
        tab.writeheader();tab.writerows(result)
    assert all(not x['loaded']for x in result if x['case']=='open')
    assert all(x['loaded']==x['points']for x in result if x['case']=='coaxial')
    rec=dict(cases=len(result),max_iterations=max(v['steps']for v in result),
        max_difference_N=max(v['max_error_N']for v in result),max_complementarity_Nmm=max(v['complementary_work_abs_Nmm']for v in result),
        kernel=sha(here/'series.hpp'),reference=sha(fit))
    (out/'受压单边性.json').write_text(json.dumps(rec,indent=2)+'\n');print(rec)
if __name__=='__main__':
    if not __debug__:raise SystemExit('run without -O')
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,default=root/'平衡/壳体验算')
    audit(p.parse_args().out)
