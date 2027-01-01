"""Same material and active constraints as 轴对称.py. Banded Cholesky on
positive tangents, sparse LU on indefinite tangents or long contact stencils.
"""
from 轴对称 import *
from 材料参数 import build
import ctypes as c,subprocess,os,hashlib
from scipy.linalg import solveh_banded
from scipy.sparse.linalg import splu
path=Path(__file__).with_name('胶唇单元.cpp')
lib=build/('q1_'+hashlib.sha256(path.read_bytes()).hexdigest()[:14]+'.so')
if not lib.exists():
    tmp=lib.with_name(str(os.getpid())+'_'+lib.name)
    subprocess.run(['g++','-std=c++17','-O3','-march=native','-ffp-contract=off','-shared','-fPIC',str(path),'-o',str(tmp)],check=True)
    tmp.replace(lib)
L=c.CDLL(str(lib))
L.cells.argtypes=[c.c_int,c.c_int,c.c_double,c.c_double]+[c.c_void_p]*7
L.cells.restype=c.c_double
L.lower.argtypes=[c.c_int,c.c_int]+[c.c_void_p]*5
L.lower.restype=c.c_int
def ptr(*arrays):return [q.ctypes.data for q in arrays]
class Fast(Solid):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        assert self.vol_log
        self.M=np.ascontiguousarray(np.stack([v[0]for v in self.points],axis=1))
        self.W=np.ascontiguousarray(np.stack([v[1]for v in self.points],axis=1))
        f=self.free
        self.order=np.lexsort((f%2,self.x[f//2,0],self.x[f//2,1]))
        self.map=np.full(self.ndof,-1,dtype=np.int32)
        self.map[f[self.order]]=np.arange(len(f))
        a=self.map[self.dofs]
        self.band=int(np.max(a.max(1)-np.where(a<0,self.ndof,a).min(1))+1)
    def constitutive(self,p,hessian=True):
        U=(p-self.x).ravel()[self.dofs]
        n=len(U)
        if hessian:
            g=np.zeros_like(U);H=np.zeros((n,8,8));J=np.empty((n,9))
        else:g=H=J=np.empty(0)
        E=L.cells(n,int(hessian),self.bulk,self.local_bulk,*ptr(self.M,self.W,self.dv,U,g,H,J))
        if hessian:return E,g,H,J.T
        return E,None,None,None
    def direction(self,H,r,shift):
        f=self.free
        assert H.format=='csr' and H.indices.dtype==np.int32 and H.indptr.dtype==np.int32
        band=np.zeros((self.band,len(f)),order='F')
        if not L.lower(self.ndof,self.band,*ptr(self.map,H.indptr,H.indices,H.data,band)):
            if shift:band[0]+=shift
            try:
                y=solveh_banded(band,-r[self.order],lower=True,overwrite_ab=True,overwrite_b=True,check_finite=False)
                v=np.empty_like(r);v[self.order]=y;return v
            except np.linalg.LinAlgError:pass
        A=H[f][:,f].tocsc()
        if shift:A+=shift*eye(len(f),format='csc')
        return splu(A,permc_spec='MMD_AT_PLUS_A',options={'SymmetricMode':True}).solve(-r)
    def solve(self,p,D,tol=4e-7,maxiter=115):
        p=p.copy();f=self.free;res=[]
        for it in range(maxiter):
            E,g,H,info=self.eval(p,D);r=g[f];err=np.max(np.abs(r))
            if err<tol:
                info.update(iter=it,residual_N=float(err));return p,info

            # Damped Newton with energy line search, no artificial anchor constraints.
            shift=0.
            for damp in range(16):
                step=self.direction(H,r,shift)
                desc=float(r@step)
                if desc<0 and np.isfinite(step).all():
                    a=min(1.,.20/max(1.e-20,abs(step).max()))
                    for trial in range(24):
                        nxt=p.copy();nxt.ravel()[f]+=a*step
                        F=self.eval(nxt,D,False)[0]
                        if F<=E+1.e-4*desc*a+1.e-14*max(1.,E):break
                        a*=.5
                    else:a=0.
                    if a>1e-7:break
                shift=max(1.e-4,shift*10)
            else:break
            p=nxt;res.append((err,E,a))
        raise RuntimeError((self.part,D,err,res[-3:]))
