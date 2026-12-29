"""Rigid contact geometry for *coaxial* barrel and ring. No velocity or motion command.

For each radius the material sections in (h*theta,z) are quadrilaterals.
The two solids intersect only if a common radius exists where the relative
translation belongs to the difference polygon of these sections. The corners
are affine in r; the union over all common radii is convex (projection of
the polytope of coincident material points) and is the convex hull of the
two endpoint polygons. The periodic copies correspond to the three starts.
"""
import math
import numpy as np
try:
    from scipy.spatial import ConvexHull
except ImportError:
    # Monotone chain fallback, for the numpy-only model reader.
    class ConvexHull:
        def __init__(self,pts):
            _,idx=np.unique(pts,axis=0,return_index=True)
            def chain(ids):
                q=[]
                for i in ids:
                    while len(q)>=2:
                        a,b=pts[q[-1]]-pts[q[-2]];c,d=pts[i]-pts[q[-1]]
                        if a*d-b*c>1.e-10:break
                        q.pop()
                    q.append(i)
                return q[:-1]
            q=chain(idx)+chain(idx[::-1])
            p=pts[q];v=np.roll(p,-1,axis=0)-p
            n=np.column_stack((v[:,1],-v[:,0]));n/=np.linalg.norm(n,axis=1)[:,None]
            self.vertices=q
            self.equations=np.column_stack((n,-np.sum(n*p,axis=1)))
from .helix import pair,P,h,NUM,backlash
from dataclasses import dataclass

class Clearance:
    def __init__(self,a=None,b=None):
        self.a,self.b=(a,b) if a is not None else pair()
        a,b=self.a,self.b
        vertices=[];self.contacts=[]
        for r in (max(a.minor,b.minor), min(a.major,b.major)):
            for xe,ze in a.poly(r):
                for xi,zi in b.poly(r):
                    vertices.append((xi-xe,zi-ze))
                    self.contacts.append((r,xe,ze,xi,zi))
        self.v=np.array(vertices)
        hull=ConvexHull(self.v)
        self.xy=self.v[hull.vertices]
        self.planes=hull.equations # signed halfspace distances, positive exterior
        self.lo,self.hi=self.xy[:,0].min(),self.xy[:,0].max()
        self.radius=(a.major+b.minor)/2
        self.backlash=backlash(a,b)
        self.fixed=np.arange(math.floor(self.lo/P)-2,math.ceil(self.hi/P)+2,dtype=float)*P
        self.X,self.Y,self.C=self.planes.T
        self.Vmin,self.Vmax=self.Y< -1e-9,self.Y>1e-9
        self.other=~(self.Vmin|self.Vmax)
    def intervals(self,psi):
        """List of CLOSED overlap intervals at clockwise angle psi (radian)."""
        x=(h*psi)%P+self.fixed
        aa=x[:,None]*self.X+self.C
        above=(-aa[:,self.Vmin]/self.Y[self.Vmin]).max(1)
        below=(-aa[:,self.Vmax]/self.Y[self.Vmax]).min(1)
        ok=(above<=below+1.e-12)&(aa[:,self.other]<=1.e-12).all(axis=1)
        return sorted(zip(above[ok],below[ok]))
    def first(self,psi):
        return float(self.intervals(psi)[0][0])
    def signed(self,D,psi):
        """SAT signed gap in unwrapped mm (separation >0). Not Euclidean distance at a corner."""
        a=(h*psi%P+self.fixed)[:,None]*self.X+self.C+self.Y*D
        return float(a.max(1).min())
    def limits(self,D,psi,eps=1e-10):
        """Free axial interval enclosing a known separated pose."""
        gaps=self.intervals(psi)
        if any(lo+eps<D<hi-eps for lo,hi in gaps):raise ValueError("The reference pose is already in material")
        return max([hi for lo,hi in gaps if hi<=D+eps],default=-math.inf),min([lo for lo,hi in gaps if lo>=D-eps],default=math.inf)
    def branches(self,psi):
        """All forbidden intervals and d(boundary depth)/d(clockwise rad)."""
        x=(h*psi)%P+self.fixed
        aa=x[:,None]*self.X+self.C
        m=np.nonzero(self.Vmin)[0];p=np.nonzero(self.Vmax)[0]
        los=-aa[:,m]/self.Y[m];his=-aa[:,p]/self.Y[p]
        out=[]
        for j in range(len(x)):
            lo,hi=los[j].max(),his[j].min()
            if lo>hi+1.e-12 or (aa[j,self.other]>1.e-12).any():continue
            a=m[los[j].argmax()];b=p[his[j].argmin()]
            out.append((lo,hi,-h*self.X[a]/self.Y[a],-h*self.X[b]/self.Y[b],a,b))
        return sorted(out)

