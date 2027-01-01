"""Sweep the free-surface material station with radial and axial flexibility.
Adjacent branches are resolved by the minimum elastic potential, independent
of the screw, detent geometry, drive mode, threshold and direction."""
from 移动检具 import Tab,projection,S,np,coverage
class Coupled(Tab):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.xv=np.unique(np.concatenate([np.linspace(a,b,9)for a,b in zip(self.s[:-1],self.s[1:])]))
        self.rv=np.interp(self.xv,self.s,self.r)
        self.W=self.N(self.xv)
    def sweep(self,q,off=0.,tol=2.e-9,details=False):
        # q: material station at transition from chamfer to cylinder.
        # D = q + uz(q) + c. Contact on the cylindrical wall uses no axial load.
        s,r,n,C,N=self.s,self.r,self.n,self.C,self.N
        j=np.searchsorted(s,q,side='right')-1
        assert 0<=j<n-1 and min(abs(s-q))>1.e-8
        R=S['Rsocket']-off
        L=N(q)
        A=np.vstack([self.A,L])
        b=np.r_[r-R,self.g0,np.interp(q,s,r)-R]
        b[j+1:n]=-999.
        if b.max()<=0:return [q+S['entry_chamfer'],0.,0.,self.crest,0.,0.,0.,0.,0.,0.,0.,0.]
        crz=self.raw[:n,n:]@L
        czz=self.raw[n:,n:]@L
        v=np.r_[s,s,q]
        for cut in range(20):
            P=A@C@A.T
            extra=A@crz
            slope=self.dr[j]
            H=N(q,1)
            fz=0.
            for it in range(24):
                f,g=projection(P,b+extra*fz,1.e-11)
                h=-(A.T@f)
                ur=C@h+crz*fz
                uz=self.raw[n:,:n]@h+czz*fz
                p=(slope+H@ur)/(1+H@uz)
                new=p*f[-1]
                if abs(new-fz)<tol:break
                fz=new
            else:raise RuntimeError((q,off,fz,new))
            rr=self.rv+self.W@ur
            need_cut=(np.max(np.where(self.xv<q,rr-R,-1000))>1.e-9 or fz< -1.e-9)
            if not need_cut:break
            a1,a2,c0,_=N.c@ur
            p0=-a2/(3*a1+1.e-30)
            dd=p0*p0-(c0+self.dr)/(3*a1+1.e-30)
            delt=np.sqrt(np.maximum(0.,dd))
            roots=np.stack([p0-delt,p0+delt])
            xv=s[:-1]+roots
            ok=(dd>0.)&(roots>0.)&(roots<self.ds)&(xv<q)
            if not np.any(ok):break
            loc=xv[ok];W=N(loc);r0=np.interp(loc,s,r)
            excess=r0+W@ur-R
            k=int(np.argmax(excess))
            if excess[k]<1.e-11:break
            A=np.insert(A,len(A)-1,W[k],axis=0)
            b=np.insert(b,len(b)-1,r0[k]-R)
            v=np.insert(v,len(v)-1,loc[k])
        else:raise RuntimeError(('continuous contact search',q,off))
        D=q+L@uz+S['entry_chamfer']
        U=.5*(h@ur+fz*(L@uz))
        n0=f[:n].sum()+f[-1]+f[2*n:-1].sum()
        pos=f[:n]@(s+uz)+f[-1]*(D-S['entry_chamfer'])
        if len(v)>2*n+1:
            v0=v[2*n:-1]
            pos+=f[2*n:-1]@(v0+N(v0)@uz)
        pos/=n0
        rr=self.rv+self.W@ur
        zz=self.xv+self.W@uz
        dep=np.max(rr-R-np.maximum(0.,zz+S['entry_chamfer']-D))
        support=17.35+self.t-min(rr)
        equi=max(abs(g*f))
        aerr=abs(fz-f[-1]*p)
        if details:
            return dict(D=D,Fr=n0,Fz=fz,pos=pos,cr=h,cz=L*fz,ur=ur,uz=uz,tip_support=f[n],apex_pressure=f[-1])
        return [D,n0,fz,pos,U,uz[0],p,it,dep,support,equi,aerr]
