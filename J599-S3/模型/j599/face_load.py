"""Small-tilt independent-cell axial load and moment estimator, compression branch only.
A geometry-sensitivity tool. Does not solve lateral rubber shear, rotation or robot motion.
"""
from .spec import config,data,read_axes
from functools import lru_cache
import math
import numpy as np
S=config['shell'];B=config['contact'];xy=read_axes()
@lru_cache(maxsize=4)
def curve(name):
    a=np.loadtxt(data/'力学'/(name+'.csv'),delimiter=',',skiprows=1)
    a.setflags(write=False)
    return a
def rotation(ax,ay):
    """Exponential of a rotation vector (ax, ay, 0) in radians."""
    w=math.hypot(ax,ay)
    if w<1.e-15:return np.eye(3)
    k=np.array([[0.,0.,ay],[0.,0.,-ax],[-ay,ax,0.]])/w
    return np.eye(3)+np.sin(w)*k+(1-np.cos(w))*k@k
def contact_map(depth,*,ax=0.,ay=0.,socket_metal=False,populated=False,G_ring=1.,G_lip=1.,sectors=144,lip_table=None):
    """Return the +z axial reaction [N] and Mx/My [N mm] about the plug reference.
    Use only on a geometrically admissible pose. All spatial offsets are reported,
    not clamped away. No support from metallic terminals is added separately.
    """
    if sectors<8 or min(G_ring,G_lip)<0:raise ValueError('invalid material or layout')
    rot=rotation(ax,ay)
    if populated and not socket_metal:raise ValueError('C requires both sides')
    t=curve('lip_populated' if populated else ('lip_socket' if socket_metal else 'lip_empty')) if lip_table is None else lip_table
    u=curve('seal_ring')
    # Depth measured at the socket guide face relative to the local tilted plug.
    # The plane relation avoids shifting a horizontal interface laterally.
    pts=(rot@np.c_[xy,np.full(128,B['lip_a'])].T).T
    local=depth+B['lip_a']-pts[:,2]
    phi=(np.arange(sectors)+.5)*2*math.pi/sectors
    r0=.5*(S['seal_r_inner']+S['Rguide'])
    arcs=np.stack([r0*np.cos(phi),r0*np.sin(phi),np.zeros(sectors)],axis=1)@rot.T
    inner=depth-arcs[:,2]
    if np.max(local)>t[-1,0]+1.e-7 or np.max(inner)>u[-1,0]+1.e-7:
        raise ValueError('local seal stroke exceeds solved interval')
    force=np.interp(local,t[:,0],t[:,1],left=0.)*G_lip
    band=np.interp(inner,u[:,0],u[:,1],left=0.)*G_ring/sectors
    M=pts[:,:2].T@force+arcs[:,:2].T@band
    return dict(lip_force_N=force,ring_force_N=band,stroke_mm=local,interface_offset_mm=pts[:,:2]-xy,
        Fz_N=float(force.sum()+band.sum()),Mx_Nmm=float(M[1]),My_Nmm=float(-M[0]))
