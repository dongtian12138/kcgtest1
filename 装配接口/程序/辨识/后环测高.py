"""One fixed depth camera. No object IDs, joint state, clock, outcome,
true calibration, key orientation or controller thresholds enter this fit.
Inputs are the two sensor depth maps, rays, reported camera calibrations and
a nominal fixture transform. The profile distance is a CAD dimension in mm.
This is not a force measurement or a release authorization."""
import numpy as np
def points(image,center):
    z,dirs,reported=image
    T=np.linalg.inv(center)@reported
    keep=np.isfinite(z)&(z>20.)&(z<10000.)
    return (dirs[keep]@T[:3,:3].T)*z[keep,None]+T[:3,3]
def measure(empty,observed,center,length,fit_rim,diagnostic=None):
    origin,axes,residual,radius=fit_rim(points(empty,center),True)
    xyz=(points(observed,center)-origin)@axes
    r=np.hypot(*xyz[:,:2].T)
    # Avoid the thin metallic outer strip and the central sheath. The
    # candidate strip uses the nominal installed dielectric topology.
    band=(r>8.6)&(r<15.28)
    window=band&(xyz[:,2]>length-18.)&(xyz[:,2]<length-11.)
    sample=xyz[window]
    def no(why):return dict(why=why,pixels=len(sample),gap_estimate_mm=None)
    if diagnostic is not None:
        diagnostic.update(candidate_counts=np.histogram(np.arctan2(sample[:,1],sample[:,0]),np.linspace(-np.pi,np.pi,13))[0].tolist())
    if len(sample)<100:return no('insufficient back face')
    xy=sample[:,:2];z=sample[:,2]
    # Cavity bottoms are behind the visible dielectric. Wires project
    # in front. Locate the densest slab before fitting its tangent plane.
    sorted_z=np.sort(z)
    count=np.searchsorted(sorted_z,sorted_z+.65,side='right')-np.arange(len(z))
    index=int(count.argmax());seed=sorted_z[index]+.325
    B=np.c_[xy,np.ones(len(z))]
    beta=np.array([0.,0.,seed])
    for cut in [1.25,1.,.85,.8,.75,.7,.7,.7,.7,.7]:
        err=z-B@beta
        weights=np.maximum(0.,1.-(err/cut)**2)**2
        if weights.sum()<60:return no('insufficient plane support')
        M=(B.T*weights)@B
        if np.linalg.cond(M)>2000:return no('ill-conditioned fit')
        beta=np.linalg.solve(M,(B.T*weights)@z)
    x,y,h=beta;err=z-B@beta
    active=np.abs(err)<.5
    sectors=np.histogram(np.arctan2(xy[active,1],xy[active,0]),np.linspace(-np.pi,np.pi,13))[0]
    if diagnostic is not None:
        diagnostic.update(seed_height=seed,condition=float(np.linalg.cond(M)),inlier_counts=sectors.tolist(),
                          x_slope=x,y_slope=y,offset=h)
    if (sectors>=4).sum()<8:return no('insufficient angular coverage')
    if np.hypot(x,y)>.06:return no('oblique or occluded')
    tangent=np.hypot(x,y);co=1./np.sqrt(1.+tangent*tangent);si=tangent*co
    mid=h-(length-15.0114)*co
    return dict(why='plane fit',pixels=len(sample),support=int(active.sum()),sectors=int(np.sum(sectors>=4)),
         empty_residual_mm=float(residual),empty_radius_mm=float(radius),plane_mad_mm=float(np.median(abs(err[active]))),
         rear_center_mm=float(h),tilt_deg=float(np.rad2deg(np.arctan(tangent))),
         center_gap_mm=float(mid),gap_estimate_mm=float(mid-19.335*si))
