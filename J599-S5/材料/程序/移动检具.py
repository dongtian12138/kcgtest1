"""Moving entry edge on a C3D10 tab. Positive D advances the plug.
r(s)+du(s) is constrained between the housing support and the swept bore.
The contact search includes undeformed CAD breaks, cubic displacement extrema
and the moving edge D-c. The base support moves with the tab, not with the bore.
"""
from 材料参数 import *
from 屏蔽簧力表 import coverage
from 夹簧配对 import projection
from scipy.interpolate import CubicSpline
class Tab:
    def __init__(self,crest=9.45,t=.107,level=3,film=3000.):
        key=tag(crest,t)+'_L%d_flex'%level
        s=np.asarray(json.loads((result/(key+'.json')).read_text())['stations_mm'])
        C=np.loadtxt(result/(key+'.csv'),skiprows=1,delimiter=',')
        assert np.allclose(C,C.T) and np.linalg.eigvalsh(C)[0]>0.
        r=np.interp(s,*profile(crest).T)
        self.s=s;self.r=r;self.n=n=len(s);self.t=t;self.crest=crest
        self.raw=C
        # Put radial contact compliance in series at the 20 sectional degrees
        # of freedom. Interpolating the same field prevents double-stiffening
        # when the moving edge passes a section already supported by the bore.
        self.C=C[:n,:n]+np.eye(n)/film
        self.N=CubicSpline(s,np.eye(n))
        self.A=np.vstack([np.eye(n),-np.eye(n)])
        self.g0=17.35+t-r
        self.dr=np.diff(r)/np.diff(s)
        self.ds=np.diff(s)
        self.key=key
    def sample(self,D,off=0.,detail=False,check=True):
        s,r,n,C,N=self.s,self.r,self.n,self.C,self.N
        q=D-S['entry_chamfer'];R=S['Rsocket']-off
        # Surface r(s)+u(s) <= R+max(0,s-q).
        b=np.r_[r-R-np.maximum(0.,s-q),self.g0]
        j=np.searchsorted(s,q,side='right')-1
        extra=0<=j<n-1 and q-s[j]>1.e-8 and s[j+1]-q>1.e-8
        if extra:
            A=np.vstack([self.A,N(q)])
            b=np.r_[b,np.interp(q,s,r)-R]
        else:A=self.A
        if b.max()<=0.:
            return [0.,0.,self.crest,0.,0.,0.,0.,0.,0.,0.]
        At=2*n
        v=np.r_[s,s,[q] if extra else []]
        is_bore=np.r_[np.ones(n),np.zeros(n),np.ones(int(extra))].astype(bool)
        for k in range(36):
            f,g=projection(A@C@A.T,b,tol=1.e-11)
            u=-C@(A.T@f)
            if not check:break
            # Search exact extrema on each piece of the deformed profile.
            # For admissible offsets the entry bevel is steeper than the strip.
            a,bp,c,d=N.c@u
            if k==0:
                slope0=c+self.dr
                slope1=slope0+self.ds*(2*bp+3*a*self.ds)
            p=-bp/(3*a+1.e-30)
            dd=p*p-(c+self.dr)/(3*a+1.e-30)
            h=np.sqrt(np.maximum(0.,dd))
            trial=np.array([p-h,p+h])
            edge=s[:-1]+trial
            ids=np.where((dd>0.)&(trial>0.)&(trial<self.ds)&(edge<q))
            if not len(ids[0]):break
            X=edge[ids];W=N(X);free=np.interp(X,s,r)
            gap=free+W@u-R
            i=gap.argmax()
            if gap[i]<1.e-9:break
            A=np.vstack([A,W[i]])
            b=np.r_[b,free[i]-R]
            v=np.r_[v,X[i]]
            is_bore=np.r_[is_bore,True]
        else:raise RuntimeError(('edge search',D,off))
        bore=f*is_bore
        normal=bore.sum()
        arm=bore@v/normal
        # Envelope derivative of the constrained elastic minimum w.r.t. D.
        slope=self.dr[j]+N(q,1)@u if extra else 0.
        axial=np.sum(f[:n]*(s>q))+(f[At]*slope if extra else 0.)
        U=.5*f@b
        d0=float((-self.raw[n,:n]@(A.T@f)))
        base=float(f[n:2*n].sum())
        if detail:return dict(f=f,u=u,D=D,q=q,R=R,v=v,outer=is_bore,pressure=bore,arm=arm,U=U,z_slope=slope)
        return [normal,axial,arm,U,d0,base,float(g.min()),float(f@g),k,float(np.max(f[:n]*(s>q)))]
    def series(self,D,off=0.,check=True):
        return np.asarray([self.sample(d,off,check=check)for d in D])
if __name__=='__main__':
    import time
    for cfg in [(9.45,.107,3),(10.505,.107,3)]:
        z=Tab(*cfg);n=coverage().sum()
        D=np.linspace(7.75,12.75,1001)
        for off in (0.,-.05,.10):
            t=time.time()
            a=z.series(D,off)
            print('time',time.time()-t)
            r,p,m,u=a[:,:4].T
            print(cfg,off,'max pressure',r.max()*n,'slope Zmin',p.min(),'Fx min',a[:,-1].max(),'min slot',a[:,4].min(),'cuts',a[:,-2].max())
            print('work',(np.trapezoid(p,D)-u[-1])*n)
            for d in [9.,9.25,9.5,9.6,9.8,9.85,9.95,10.,10.1,10.2,10.22,10.25,10.3,10.4,10.5,10.6,10.65,11.,12.]:
                k=np.argmin(abs(D-d));print(d,*(round(float(y),4) for y in [n*r[k],n*p[k],n*(.18*r[k]-p[k]),m[k],n*u[k]]))
