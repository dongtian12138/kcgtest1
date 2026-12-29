"""Axial profile from the three large toroidal surfaces of the TE reference."""
from . import data,config
import numpy as np
S=config['shell']
sections=np.array([7.67,7.868533,12.898106,13.73])
bs=np.unique(np.r_[np.linspace(7.67,7.868533,3),np.linspace(7.868533,12.898106,22),10.28132629,np.linspace(12.898106,13.62,5)])
def radius(q):
    a=np.asarray(q)
    def arc(r0,R,x,sgn=1):return r0+sgn*np.sqrt(np.maximum(0.,R**2-(a-x)**2))
    return np.where(a<sections[1],arc(17.4283142,.3556,8.001),np.where(a<sections[2],arc(11.7475,6.477,10.28132629),arc(18.8341,1.27,13.4112,-1)))
