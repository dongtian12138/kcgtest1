"""Whole cycles, signed local deficits, subcycle work and C++ parity."""
from 材料参数 import *
from 胶唇记忆 import LipHistory
from 回线建表 import trapz
import subprocess,ctypes
def compiler():
    src=build/'lip_compare.cpp'
    src.write_text('''#include "lip_history.hpp"
extern "C" void trial(double d,double old,double loading,double slope,
                      const double* peaks,const double* K,int m,int n,double* out){
    auto v=lip_memory::trial(d,old,loading,slope,peaks,K,m,n);
    out[0]=v.force;out[1]=v.tangent;out[2]=v.peak;
}
''')
    target=src.with_suffix('.so')
    subprocess.run(['g++','-std=c++17','-shared','-fPIC','-O2','-I',str(Path(__file__).parent),str(src),'-o',str(target)],check=True)
    q=ctypes.CDLL(str(target)).trial
    q.argtypes=[ctypes.c_double]*4+[ctypes.c_void_p]*2+[ctypes.c_int]*2+[ctypes.c_void_p]
    q.restype=None
    return q
def validate(tag,q):
    X=LipHistory.read(data/('local_lip_'+tag+'.npz'))
    s=np.loadtxt(data/('lip_'+tag+'.csv'),delimiter=',',skiprows=1)
    D,F,R=s[:,0],s[:,1],s[:,3];n=B['count']
    assert np.max(abs(X.branch(D,X.end,F)-R))*n<1.e-8
    at_knots=[];Mgrid=np.unique(np.r_[np.linspace(X.d0,X.end,1001),X.peak[1:]])
    closure=0.;min_partial=0.;min_signed=0.;negative_area=0.;min_before=0.;rev=0.
    for m in Mgrid[1:]:
        z=np.unique(np.r_[D[D<m],X.d0+X.xi*(m-X.d0)])
        L=np.interp(z,D,F)
        b=X.branch(z,m,L)
        delta=L-b
        cyc=float(trapz(delta,z)*n)
        work=float(X.cycle(m)*n)
        closure=max(closure,abs(cyc-work))
        U=np.r_[0.,np.cumsum(.5*(L[:-1]+L[1:])*np.diff(z))]
        W=U[-1]-np.r_[np.cumsum((.5*(b[1:]+b[:-1])*np.diff(z))[::-1])[::-1],0.]
        min_partial=min(min_partial,float(W.min()*n))
        min_signed=min(min_signed,float(delta.min()*n))
        negative_area=min(negative_area,float(trapz(np.minimum(0.,delta),z)*n))
        min_before=min(min_before,float(min(b[L==0])*n))
        for j in [len(z)//3,2*len(z)//3]:
            rev=max(rev,abs(X.ledger(z[j],m,U[j])-W[j])*n)
        if m in X.peak:
            at_knots.append(dict(M_mm=float(m),cycle_work_Nmm=work,min_force_N=float(b.min()*n),
                  min_deficit_N=float(delta.min()*n),negative_deficit_area_Nmm=float(trapz(np.minimum(delta,0.),z)*n)))
    assert closure<1.e-8 and rev<1.e-8
    # Random accepted and rejected steps, new historical maxima and unloading.
    rng=np.random.default_rng(20261231)
    out=np.empty(3)
    dif=np.zeros(3);tests=0
    for h in range(40):
        m=float(rng.uniform(X.d0,X.end))
        if h<len(X.peak):m=float(X.peak[h])
        old=0.
        for x in np.r_[np.linspace(X.d0-.01,m,27),rng.uniform(X.d0,m,257),m,np.linspace(m,X.d0-.01,80)]:
            load=np.interp(x,D,F);t=0.
            if D[0]<x<D[-1]:
                j=np.searchsorted(D,x,side='right')-1;t=(F[j+1]-F[j])/(D[j+1]-D[j])
            q(x,old,load,t,X.peak.ctypes.data,X.delta.ctypes.data,*X.delta.shape,out.ctypes.data)
            a=X.trial(x,old,load,t)
            dif=np.maximum(dif,abs(a-out))
            if tests%11 or x<=X.d0:old=a[2] # rejected trials must not alter memory
            tests+=1
        assert old==0.
    assert np.max(dif)<1.e-7
    result0=dict(variant=tag,rows=len(X.peak),points=len(X.xi),grid_tested=len(Mgrid)-1,
        force_and_tangent_cpp_tests=tests,max_cpp_abs_difference=dif.tolist(),
        max_full_return_abs_diff_N=float(n*max(abs(X.branch(D,X.end,F)-R))),
        max_work_quadrature_diff_Nmm=closure,max_partial_ledger_diff_Nmm=rev,
        minimum_work_since_insertion_Nmm=min_partial,minimum_signed_deficit_N=min_signed,
        minimum_signed_negative_area_Nmm=negative_area,minimum_unloaded_contact_force_N=min_before,at_knots=at_knots,
        positive_whole_cycles=all(x['cycle_work_Nmm']>=-1.e-10 for x in at_knots))
    print(tag,{k:v for k,v in result0.items() if k!='at_knots'})
    return result0
if __name__=='__main__':
    fn=compiler()
    dump(result/'胶唇记忆复核.json',[validate(v,fn)for v in ('empty','socket')])
