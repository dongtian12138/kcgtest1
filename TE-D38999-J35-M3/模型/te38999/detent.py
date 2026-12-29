"""Gear envelope in the plug's rearward frame, both rings fixed to the keyed shell."""
import numpy as np,math
from . import config,data
L=config['ratchet']
def outline(row,teeth=L['count'],offset=L['offset'],height=None,balance=.5):
    """Clockwise sleeve motion is -phi in the assembled socket frame."""
    u=L['angular_root_fraction'];v=L['angular_tip_fraction']
    if not 0.<balance<1.:raise ValueError('invalid flank')
    theta=np.array([u/2,balance-v/2,balance+v/2,1.-u/2])
    if np.any(np.diff(theta)<=0):raise ValueError('invalid crest')
    phase=(np.arange(teeth)[:,None]+theta[None,:]+row*offset)*2*np.pi/teeth
    h=L['tip']-L['root'] if height is None else height
    r=np.array([0.,h,h,0.])+L['root']
    a=np.stack([r*np.cos(phase),r*np.sin(phase)],-1)
    return a.reshape(-1,2)
def radius(angle,row=0,teeth=L['count'],**kw):
    p=outline(row,teeth,**kw)
    x=np.asarray(angle)%(2*math.pi)
    ids=np.searchsorted(np.unwrap(np.arctan2(p[:,1],p[:,0])),x)
    a=p[(ids-1)%len(p)];b=p[ids%len(p)]
    u=b-a
    return (a[...,0]*b[...,1]-a[...,1]*b[...,0])/(np.cos(x)*u[...,1]-np.sin(x)*u[...,0])

def state(theta,mu=L['mu']):
    """Return conservative effort and positive/negative friction capacities.
    Positive theta is clockwise as seen from the wire side. The actual moment
    on the ring is minus the conservative effort minus the resisting friction.
    """
    from functools import lru_cache
    if not 0<=mu<1:raise ValueError('mu')
    a=_table()
    tg=np.asarray(theta,dtype=float)%a[-1,0]
    i=tg/a[-1,0]*(len(a)-1)
    j=np.clip(np.floor(i).astype(int),0,len(a)-2)
    def interp(k,offset=0):
        id=(j+offset)%(len(a)-1)
        return a[id,k]+(i-j)*(a[id+1,k]-a[id,k])
    def slip(sign):
        return L['spring_groups']*sum(mu*interp(6,b)*interp(9,b)/(interp(10,b)-sign*mu*interp(11,b))for b in [0,(len(a)-1)//2])
    return dict(deriv_Nmm=interp(3),positive_limit_Nmm=slip(1),negative_limit_Nmm=slip(-1),
        lift_1_mm=interp(1),lift_2_mm=interp(2),single_radial_1_N=interp(6),single_radial_2_N=interp(7))
from functools import lru_cache
@lru_cache(None)
def _table():
    t=np.loadtxt(data/'力学/ratchet.csv',delimiter=',',skiprows=1)
    assert np.allclose(t[0,1:],t[-1,1:])and np.all(np.diff(t[:,0])>0)
    return t
@lru_cache(None)
def blade_table():
    a=np.loadtxt(data/'力学/blade.csv',delimiter=',',skiprows=1)
    z=np.unique(a[:,0])
    return z,a.reshape(len(z),2,-1,5)
def blade_section(d,side=0):
    """FE central plane [radial,tangential] interpolated from released fields."""
    q,t=blade_table()
    if not 0<=d<=q[-1]:raise ValueError('blade deflection')
    hi=np.clip(np.searchsorted(q,d),1,len(q)-1)
    w=(d-q[hi-1])/(q[hi]-q[hi-1])
    z=t[hi-1,side]*(1-w)+t[hi,side]*w
    return z[:,1:3]+z[:,3:5]
