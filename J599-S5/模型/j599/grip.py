"""Radial approach to the actual V-fluted and scalloped sleeve geometry.
Only valid for approach from the exterior. Use the full indexed mesh for undercuts,
end faces, signed closest distances or tangential sliding against slot walls.
"""
import numpy as np,math
from .spec import data,config
S=config['shell'];U=S['grip'];H=S['ring_out'];R=U['nose_radius'];L=U['back_radius']
def shape(phi,s):
    """Outermost material radius along the radial ray at azimuth phi [rad], sleeve z station s [mm].
    Returns (radius, feature). Outside a sleeve axial station returns NaN.
    Feature: 1 plain / bevel, 2 V groove, 3 scallop. Printing has zero mechanical thickness.
    """
    phi,s=np.broadcast_arrays(np.asarray(phi,float),np.asarray(s,float))
    z=[S['ring_front'],S['ring_front']+.06,S['ring_step'],U['chamfer_end'],U['ridge_end'],U['chamfer_back'],S['ring_end']-.18,S['ring_end']]
    r=np.interp(s,z,[R-.06,R,R,H,H,L,L,L-.18],left=np.nan,right=np.nan)
    which=np.where(np.isnan(r),0,1)
    width=2*np.pi/U['sectors'];a=(phi-np.deg2rad(U['slot_phase_deg']))%width
    d=np.deg2rad(U['flute_pitch_deg']);m=.5*(U['n_per_sector']-1)
    j=np.clip(np.rint((a-.5*width)/d+m),0,2*m)
    gap=abs(a-.5*width-d*(j-m))
    f=np.deg2rad(U['flute_opening_deg'])*.5
    root=H-U['flute_depth'];t=H*np.sin(f)/(H*np.cos(f)-root)
    ridge=t*root/np.maximum(t*np.cos(gap)-np.sin(gap),1.e-9)
    mask=(ridge<r)&(s>=6.12)&(s<=16.47)
    r=np.where(mask,ridge,r);which=np.where(mask,2,which)
    w=.5*U['flat_width'];v=np.minimum(a,width-a)
    h=np.maximum(0.,s-U['flat_end']+w)
    mask=(s>=5.67)&(r*np.cos(v)>=U['flat_bottom'])&((r*np.sin(v))**2+h**2<=w*w)
    r=np.where(mask,U['flat_bottom']/np.cos(v),r)
    return r,np.where(mask,3,which)
def profiles(n=7200,stations=(4.,8.,11.5,15.,18.)):
    a=np.arange(n)*2*np.pi/n;z=np.asarray(stations)
    r,t=shape(a[None,:],z[:,None])
    return a,z,r,t
def read_surface(name='nut',frame='cad'):
    """CAD frame +z to plug cable. The robot hand camera frame has Ry(pi).
    This is a frame adapter, not an assertion that the old inertias or contacts are interchangeable.
    """
    with np.load(data/'表面/J599_contact.npz',allow_pickle=False)as a:
        v=a[name+'_v'];f=a[name+'_f']
    if frame=='hand':
        if name in ('nut','core','rear_collar','rear_stop','snap_ring','band','body_rear'):v=v*[-1.,1.,-1.]
    elif frame!='cad':raise ValueError(frame)
    return np.asarray(v,dtype='<f8'),np.asarray(f,dtype='<i4')
def bvh(name='nut',frame='cad'):
    import fcl
    v,f=read_surface(name,frame)
    shape=fcl.BVHModel();shape.beginModel(len(f),len(v));shape.addSubModel(v,f);shape.endModel()
    return fcl.CollisionObject(shape)
