"""A three-start stub thread with finite ends. One function feeds CAD, collision and gauges.

Unwrap with x = h*theta, h = lead/(2*pi). For a tooth centre c the axial
coordinates of the two flanks at radius r are c +- w(r). Both widths and
end cuts are affine in r. The physical 3D surfaces remain right handed.
"""
from dataclasses import dataclass,replace
import numpy as np
from .spec import config
import math
D=config['thread']
P=float(D['pitch']); LEAD=float(D['lead']); h=LEAD/(2*math.pi)
TAN=math.tan(math.radians(90-D['included_angle_deg']/2))
NUM=D['starts']
assert math.isclose(LEAD,NUM*P)

@dataclass(frozen=True)
class Tooth:
    outer:bool
    minor:float
    pitch_r:float
    major:float
    # At the root of external material or root of the internal groove.
    nose:float
    end:float
    slope:float
    relief:float
    phase:float
    @property
    def span(self):return self.major-self.minor
    def width(self,r):
        return P/4+(-1 if self.outer else 1)*(r-self.pitch_r)/TAN
    def cmax(self,r):
        # For external teeth the nose is a radial truncation, close to a plane in x,y.
        return -self.nose-self.width(self.minor)-self.slope*(r-self.minor)/self.span
    def zlo(self,r):
        if self.outer:return -self.end-self.relief*(self.major-r)/self.span
        return self.nose+self.slope*(self.major-r)/self.span
    def zhi(self,r,q):
        if self.outer:return self.cmax(r)+q
        return self.end+self.relief*(r-self.minor)/self.span
    def eval(self,a,b,t,j=0,extra=0.):
        """Normalized radius, flank and axial coordinates in [0,1]; optional embedment into base for CAD union."""
        r=self.minor+a*self.span+extra*(a-1 if self.outer else a)
        q=(2*b-1)*self.width(r)
        z=(1-t)*self.zlo(r)+t*self.zhi(r,q)
        theta=(z-q-self.phase)/h + (2*math.pi/NUM)*j
        return np.stack(np.broadcast_arrays(r*np.cos(theta),r*np.sin(theta),z),axis=-1)
    def poly(self,r):
        """Four corners in (h*theta,z). Used by the independent clearance computation."""
        w=self.width(r)
        return np.array([(z-q-self.phase,z) for q in (-w,w) for z in (self.zlo(r),self.zhi(r,q))])
    def volume(self):
        # cylindrical Jacobian r/h in (r,s,q) coordinates; the integrand is cubic
        x,y=np.polynomial.legendre.leggauss(4);r=self.minor+(x+1)*.5*self.span
        return float(np.dot(y,r*(self.zhi(r,0.)-self.zlo(r))*self.width(r)*self.span/h))

def pair(external=None, internal=None, root_phase=None, trim=D['start_trim_deg'], relief=D['rear_relief'], exit_relief=D['nut_exit_relief']):
    e=external if external is not None else D['external_radius']
    i=internal if internal is not None else D['internal_radius']
    a=Tooth(True,*e,D['leading_root'],D['last_full'],h*math.radians(trim),relief,0.)
    # Preserve the observed 0.254 mm tip lead-in and indexed cut relative to the master.
    a=replace(a,phase=(a.cmax(a.minor)-h*math.radians(D['start_theta_deg']))%P)
    b=Tooth(False,*i,D['nut_start_at_root'],D['nut_end_at_tip'],(i[2]-i[0])/TAN,exit_relief,(D['nut_groove_phase'] if root_phase is None else root_phase)+P/2)
    assert a.minor<b.minor<a.major<b.major and b.pitch_r>a.pitch_r
    return a,b

def rotate(p,theta):
    c,s=math.cos(theta),math.sin(theta)
    return p @ np.array([[c,s,0],[-s,c,0],[0,0,1.]])

def oriented_faces(nr,nw,nz):
    # integer grid indices uniquely identify shared edges, including the corners
    sides=[]
    for i in range(3):
        j,k=(i+1)%3,(i+2)%3
        shape=(nr,nw,nz)
        for face in (0,1):
            v=np.zeros((shape[j]+1,shape[k]+1,3),dtype=np.int32)
            v[:,:,i]=face*shape[i]
            v[:,:,j],v[:,:,k]=np.mgrid[:shape[j]+1,:shape[k]+1]
            a,b,c,d=v[:-1,:-1],v[1:,:-1],v[1:,1:],v[:-1,1:]
            # Parameter orientation det(dX/d(a,b,t)) is negative. Select
            # the shorter diagonal where the helical mapping has a shear.
            q=np.stack([a,b,c,a,c,d],axis=2) if i==0 else np.stack([a,b,d,b,c,d],axis=2)
            q=q.reshape(-1,3,3)
            if face:q=q[:,::-1]
            sides.append(q)
    f=np.concatenate(sides)
    v,inv=np.unique(f.reshape(-1,3),axis=0,return_inverse=True)
    return v/np.array([nr,nw,nz]),inv.reshape(-1,3).astype(np.int32)

def mesh(item,nr=8,nw=60,nz=330,allstarts=True):
    grid,f=oriented_faces(nr,nw,nz)
    p=item.eval(*grid.T)
    if allstarts:
        f=np.concatenate([f+j*len(p) for j in range(NUM)])
        p=np.concatenate([rotate(p,j*2*math.pi/NUM) for j in range(NUM)])
    return np.ascontiguousarray(p),np.ascontiguousarray(f)

def backlash(a,b):
    # Opposite flanks take up clearance a half-angle from the axial normal.
    return 2*(b.pitch_r-a.pitch_r)/TAN

