"""Standalone contact insert: quasi-static 128-cell wrench about the plug's front centre.

This is a local reduced submodel once counterpart channels are registered. It never
pairs a pin with a different bore. It does not move any object or choose a command.
Inputs are the relative pose of the two inserts, displacement e of the socket holes
and a sliding direction for a Coulomb bound. Output is the reaction on the plug.
"""
import numpy as np
from .spec import read_axes,config
from .reduced import axial
from .components import seal
def array_wrench(D,xy=(0.,0.),R=None,pattern_error=None,sliding=0,
                 seal_G_MPa=None,root_spring=None,**kwargs):
    """D in mm. R maps plug to socket when identity is aligned. Positive sliding
    means forward travel. Zero returns the elastic component and static drag
    capacity separately. No radial seal load is inferred from the axial table.
    """
    if sliding not in (-1,0,1):raise ValueError('sliding direction must be -1, 0, or +1')
    R=np.eye(3) if R is None else np.asarray(R,float)
    if R.shape!=(3,3) or not np.allclose(R.T@R,np.eye(3),atol=1.e-9) or np.linalg.det(R)<0 or R[2,2]<=0.:
        raise ValueError('R must be a right handed near-aligned orientation')
    axes=read_axes()
    e=np.zeros_like(axes) if pattern_error is None else np.asarray(pattern_error,float)
    if e.shape!=axes.shape:raise ValueError('expected 128 by 2 counterbore offsets in mm')
    neck=np.c_[axes,np.zeros(len(axes))]@R.T
    offset=neck[:,:2]+np.array(xy)-axes-e
    # The active end points along -Z. D_i is the first-order local projection.
    depths=D-neck[:,2]
    if D<=config['contact']['pin_z'] and depths.max()<=config['contact']['pin_z']:
        offset*=0.
    # Detect loss of registration using the closest alternative hole. Do not
    # silently clamp lateral motion or return the load of the intended hole.
    a=axes+e
    tips=neck[:,:2]+np.array(xy)+config['contact']['pin_z']*R[:2,2]
    diff=tips[:,None]-a[None]
    nearest=np.argmin(np.sum(diff**2,axis=2),axis=1)
    if np.any(nearest!=np.arange(len(axes))) and depths.max()>config['contact']['pin_z']:
        raise ValueError('contact pairing changed: use a general collision model')
    points=[];cache={}
    for k,(v,dx,arm) in enumerate(zip(depths,offset,neck)):
        key=(float(v),*dx)
        if key not in cache:
            cache[key]=axial(float(v),offset=dx,tilt=R[:2,2],root_spring=root_spring,**kwargs)
        q=cache[key]
        if q['blocked']:
            return dict(blocked=True,contact_id=k+1,overlap_mm=q['face_overlap_mm'])
        sealF=seal(v,'lip',seal_G_MPa)['force_N'] if seal_G_MPa is not None else 0.
        fx,fy=q['lateral_N'];mx,my=q['moment_gradient_Nmm']
        F=np.array([-fx,-fy,q['elastic_axial_N']+sliding*q['drag_N']+sealF])
        M=np.cross(arm,F)+np.cross(R[:,2],[-mx,-my,0.])
        points.append([*F,*M,q['drag_N'],q['energy_Nmm'],q['leaf_sum_N'],sealF,q['lever_deflection_mm'],q['pin_support_moment_Nmm']])
    points=np.asarray(points)
    total=np.sum(points,axis=0)
    return dict(blocked=False,force_N=total[:3],moment_Nmm=total[3:6],sliding_capacity_N=total[6],
              dry_contact_energy_Nmm=total[7],engaged_leaves_cells=int(np.sum(points[:,8]>1.e-9)),
              lips_N=total[9],max_tip_deflection_mm=max(points[:,10]),max_root_moment_Nmm=max(points[:,11]),
              per_contact=points)

