"""Radial envelope of the TE reference flats and barrel. Use the full mesh on side walls."""
import math,numpy as np
from . import config,data
S=config['shell'];U=S['grip']
def radius(s):
    s=np.asarray(s);lo=S['ring_step'];ri=U['nose_radius'];R=U['fillet_radius']
    smooth=ri+R-np.sqrt(np.maximum(0.,R**2-(np.clip(s-lo,0.,R))**2))
    r=np.where(s<U['chamfer_front'],smooth,np.interp(s,[U['chamfer_front'],U['full_diameter_from'],U['full_diameter_to'],U['chamfer_rear']],[U['front_chamfer_r'],S['ring_out'],S['ring_out'],U['front_chamfer_r']]))
    return np.where((s<S['ring_front'])|(s>S['ring_end']),np.nan,np.where(s>U['chamfer_rear'],U['retainer_r'],r))
def shape(angle,s):
    step=2*np.pi/U['arcs'];a=np.abs((angle+.5*step)%step-.5*step);r=radius(s)
    cut=(r*np.sin(a)<=U['cut_width']/2)&(r*np.cos(a)>U['cut_plane'])
    return np.where(cut,U['cut_plane']/np.cos(a),r),np.where(cut,3,np.isfinite(r).astype(int))
def read_surface(key):
    a=np.load(data/'表面/M3_contact.npz',allow_pickle=False)
    return a[key+'_v'].astype(float),a[key+'_f']
