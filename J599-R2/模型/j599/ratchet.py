"""Face ratchet definitions shared between CAD, the contact rig and the viewer.

Local +s points from the plug rim to the cable. The moving disk is the
forward disk. Positive psi is clockwise when looking from the cable end.
Lengths in mm. Gear count and loading are replaceable reference values.
"""
import math
import numpy as np
from .spec import config
ref=config['ratchet']
def depth(phi,n=ref['count'],height=ref['height'],broad=ref['broad_fraction']):
    t=np.remainder(np.asarray(phi)*(n/(2*math.pi)),1.)
    return height*np.minimum(t/broad,(1.-t)/(1.-broad))
def lift(psi,n=ref['count'],height=ref['height'],broad=ref['broad_fraction']):
    """Required forward translation of the rotating disk for nonpenetration.
    For an asymmetric triangular wave f, max_t(f(t+psi)-f(t))=f(psi),
    with the lower bound attained at t=0 and the upper bound from both flank slopes.
    """
    return depth(psi,n,height,broad)
def wave_bounds(psi,setback):
    return ref['wave_low']+setback,ref['wave_high']-float(lift(psi))
def sector_check(psi,theta):
    return depth(theta)-depth(theta+psi)+lift(psi)
