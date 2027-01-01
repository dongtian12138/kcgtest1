"""One aperture, units mm, N/MPa. Only accepted steps commit the new peak."""
from pathlib import Path
import numpy as np
class LipHistory:
    def __init__(self,peak_mm,xi,deficit_N_MPa):
        self.peak=np.asarray(peak_mm);self.xi=np.asarray(xi);self.delta=np.asarray(deficit_N_MPa)
        assert self.delta.shape==(len(self.peak),len(self.xi)) and np.all(np.diff(self.peak)>0)
        assert np.allclose(self.xi,np.linspace(0.,1.,len(self.xi))) and np.isfinite(self.delta).all()
        assert np.max(np.abs(self.delta[:,[0,-1]]))<1.e-10
        self.d0=float(self.peak[0]);self.end=float(self.peak[-1])
        self.S=np.zeros_like(self.delta)
        self.S[:,1:]=np.cumsum(np.diff(self.xi)*.5*(self.delta[:,1:]+self.delta[:,:-1]),axis=1)
    @classmethod
    def read(cls,path):
        with np.load(path,allow_pickle=False)as f:
            return cls(f['peak_mm'],f['xi'],f['deficit_N_MPa'])
    def _pair(self,M):
        k=min(len(self.peak)-2,max(0,int(np.searchsorted(self.peak,M,side='right'))-1))
        return k,(M-self.peak[k])/(self.peak[k+1]-self.peak[k])
    def trial(self,D,history,loading_N_MPa,tangent_N_per_mm_MPa=0.):
        """Return signed force, tangent and candidate max insertion from *prior* memory.
        D and history are local to a single aperture. Apply the shear modulus once,
        to force and tangent. Start with zero memory, restore it on a restart.
        """
        if D<=self.d0:return 0.,0.,0.
        M=min(self.end,history)
        if D>=M:return loading_N_MPa,tangent_N_per_mm_MPa,min(D,self.end)
        j,w=self._pair(M)
        q=(D-self.d0)/(M-self.d0)*(len(self.xi)-1)
        i=min(int(q),len(self.xi)-2);v=q-i
        a,b=(1.-w)*self.delta[j,i:i+2]+w*self.delta[j+1,i:i+2]
        return loading_N_MPa-(a+(b-a)*v),tangent_N_per_mm_MPa-(b-a)*(len(self.xi)-1)/(M-self.d0),M
    def branch(self,D,M,loading):
        """Vectorized single-return evaluation on a sequence of D samples."""
        D=np.asarray(D)
        M=min(self.end,M)
        if M<=self.d0:return np.asarray(loading)
        j,w=self._pair(M)
        y=(1.-w)*self.delta[j]+w*self.delta[j+1]
        return np.asarray(loading)-np.interp((D-self.d0)/(M-self.d0),self.xi,y,left=0.,right=0.)
    def ledger(self,D,M,loading_work_D):
        """Work since separation. Integral, not a claim of recoverable strain energy.
        'loading_work_D' is the integral of the loading branch up to D. Reject
        measurements containing a hidden negative cycle instead of clipping it.
        """
        M=min(M,self.end)
        if M<=self.d0 or D>=M:return loading_work_D
        j,w=self._pair(M)
        q=max(0.,(D-self.d0)/(M-self.d0))
        i=min(len(self.xi)-2,int(q*(len(self.xi)-1)))
        h=q-self.xi[i]
        def integral(k):
            a,b=self.delta[k,i:i+2]
            return self.S[k,-1]-self.S[k,i]-h*(a+.5*h*(b-a)*(len(self.xi)-1))
        return loading_work_D+(M-self.d0)*((1.-w)*integral(j)+w*integral(j+1))
    def cycle(self,M):
        """Closed loading/return work. May be signed, never forced positive."""
        return self.ledger(self.d0,M,0.)
