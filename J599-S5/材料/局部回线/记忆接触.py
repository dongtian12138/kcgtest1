"""A/B local seal return law. Units mm and N per aperture per MPa.
No fitted preload. Historical maximum D is a material state, separate from
whether the metal shoulder has touched or whether the ring has rotated.
"""
import numpy as np
from pathlib import Path
class Contact:
    def __init__(self,d0,end,load,peaks,marks,deficits):
        self.start=float(d0)
        self.end=float(end)
        self.L=np.ascontiguousarray(load,dtype=float)
        self.M=np.ascontiguousarray(peaks,dtype=float)
        self.R=np.ascontiguousarray(marks,dtype=float)
        self.K=np.ascontiguousarray(deficits,dtype=float)
        self.N=len(self.L)
        self.dx=(self.end-self.start)/(self.N-1)
        self.D=np.linspace(self.start,self.end,self.N)
        assert np.all(np.isfinite(self.L)) and np.all(np.isfinite(self.K))
        assert len(self.M)==len(self.R) and self.K.shape==(len(self.M),self.N)
        assert np.all(np.diff(self.M)>0.) and self.M[0]==self.start and self.M[-1]==self.end
        assert np.all(self.R<=self.M) and np.all(self.R>=self.start)
        self.I=np.zeros_like(self.K)
        self.I[:,1:]=np.cumsum(.5*self.dx*(self.K[:,1:]+self.K[:,:-1]),axis=1)
        self.IL=np.r_[0.,np.cumsum(.5*self.dx*(self.L[1:]+self.L[:-1]))]
    def save(self,path):
        np.savez_compressed(path,D_mm=self.D,load_N_MPa=self.L,peak_mm=self.M,
                            release_mm=self.R,deficit_N_MPa=self.K)
    @classmethod
    def open(cls,source='empty'):
        path=(Path(__file__).resolve().parent/'力表'/('local_lip_'+source+'.npz')
              if source in ('empty','socket')else Path(source))
        with np.load(path,allow_pickle=False) as z:
            x=z['D_mm']
            assert np.allclose(x,np.linspace(x[0],x[-1],len(x)),atol=1.e-10,rtol=1.e-13)
            return cls(x[0],x[-1],z['load_N_MPa'],z['peak_mm'],z['release_mm'],z['deficit_N_MPa'])
    def _piece(self,row,x):
        if x<self.start:return 0.,0.
        if x>=self.end:return row[-1],0.
        t=(x-self.start)/self.dx
        j=min(self.N-2,int(t))
        a,b=row[j],row[j+1]
        return a+(b-a)*(t-j),(b-a)/self.dx
    def _integral(self,row,I,x):
        if x<=self.start:return 0.
        if x>=self.end:return I[-1]+(x-self.end)*row[-1]
        t=(x-self.start)/self.dx
        j=min(self.N-2,int(t))
        v=t-j
        return I[j]+self.dx*v*(row[j]+.5*v*(row[j+1]-row[j]))
    def _weights(self,m):
        k=min(len(self.M)-2,max(0,int(np.searchsorted(self.M,m,side='right'))-1))
        w=(m-self.M[k])/(self.M[k+1]-self.M[k])
        return ((k,1.-w),(k+1,w)),(1.-w)*self.R[k]+w*self.R[k+1]
    def trial(self,D,prior=0.,G_MPa=1.,loading=None,tangent=0.):
        """Pure step. Commit the returned state once after accepting a step.
        Units of optional loading and tangent are per MPa. G is applied once.
        Returned force >0 opposes insertion. Negative axial force is possible
        when the aperture has expanded behind the rear edge of the face plate.
        """
        if G_MPa<0 or not np.isfinite(D+prior+G_MPa):raise ValueError('invalid depth, history or modulus')
        if D<=self.start:return 0.,0.,0.
        if loading is None:loading,tangent=self._piece(self.L,D)
        m=min(float(prior),self.end)
        if D>=m:return G_MPa*loading,G_MPa*tangent,min(D,self.end)
        rows,r=self._weights(m)
        for j,w in rows:
            if w==0.:continue
            if D<r:
                slope=(self.R[j]-self.start)/(r-self.start)
                x=self.start+slope*(D-self.start)
            else:
                slope=(self.M[j]-self.R[j])/(m-r)
                x=self.R[j]+slope*(D-r)
            f,k=self._piece(self.K[j],x)
            loading-=w*f
            tangent-=w*slope*k
        return G_MPa*loading,G_MPa*tangent,m
    def branch(self,D,m):
        D=np.asarray(D,dtype=float)
        m=min(float(m),self.end)
        F=np.interp(D,self.D,self.L,left=0.)
        if m<=self.start:return F
        rows,r=self._weights(m)
        for j,w in rows:
            if w==0.:continue
            a=self.R[j];b=self.M[j]
            p=np.zeros_like(D)+self.start
            if r>self.start:p=self.start+(D-self.start)*(a-self.start)/(r-self.start)
            if m>r:p=np.where(D>=r,a+(D-r)*(b-a)/(m-r),p)
            F=F-w*np.where((D>self.start)&(D<m),np.interp(p,self.D,self.K[j]),0.)
        return F
    def work(self,D,m):
        """External work on a unit-modulus cell since separation.
        This is the force integral, not independently measured heat or strain energy.
        """
        m=min(float(m),self.end)
        W=self._integral(self.L,self.IL,D)
        if D>=m or m<=self.start:return W
        D=max(self.start,D)
        rows,r=self._weights(m)
        for j,w in rows:
            for p,q,a,b in ((self.start,r,self.start,self.R[j]),(r,m,self.R[j],self.M[j])):
                if w==0. or q<=p or D>=q:continue
                if b==a:
                    W+=w*(q-max(D,p))*self._piece(self.K[j],a)[0]
                else:
                    x=a+(max(D,p)-p)*(b-a)/(q-p)
                    I=lambda y:self._integral(self.K[j],self.I[j],y)
                    W+=w*(I(b)-I(x))*(q-p)/(b-a)
        return W
    def cycle(self,m):
        return self.work(self.start,m)
