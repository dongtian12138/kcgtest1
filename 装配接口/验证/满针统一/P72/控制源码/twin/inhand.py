"""Estimate a point and normal on the axis of the carried shell.
Only measured depth patches registered to the encoded hand are used.
The plane fit is axisymmetric. Key pattern and ring clocking are excluded.
Units mm; the returned transform is from the nominal upward work frame.
"""
from __future__ import annotations
import numpy as np
from .arm import inv,tf,flip,H_B
from .proof import read
def face(points):
    # Rear dielectric annulus inside the ferrule, outside the conductor fan.
    # No azimuth labels. Refit after recentering on the cylindrical body.
    ctr=np.zeros(2)
    for _ in range(2):
        r=np.linalg.norm(points[:,:2]-ctr,axis=1)
        ok=(r>=9.2)&(r<=14.8)&(points[:,2]>27.)&(points[:,2]<33.)
        xyz=points[ok]
        if len(xyz)<90:return None
        A=np.c_[xyz[:,:2],np.ones(len(xyz))]
        v=xyz[:,2]
        h=np.array([0.,0.,np.median(v)])
        for k in range(8):
            residual=v-A@h
            # Fit an intercept. Poor returns inside open holes can change
            # its value. Only the slope is used to measure inclination.
            s=max(.1,1.4826*np.median(np.abs(residual-np.median(residual))))
            weights=1./(1.+(residual/(2*s))**2)
            B=A.T*weights;M=B@A
            if np.linalg.cond(M)>2.e4:return None
            h=np.linalg.solve(M,B@v)
        n=np.r_[-h[:2],1.];n/=np.linalg.norm(n)
        if s>.75 or n[2]<np.cos(np.radians(6.)):return None
        # Profile between retention shoulder and shell end, fitted with
        # unknown effective radius inside its CAD crest/root range.
        p=points[(r>15.5)&(r<21.)]
        z=p@n
        p=p[(z>25.100000)&(z<28.260000)]
        if len(p)<50:return None
        side=p[:,:2]-n[:2]*(p[:,2:3]-h[2])
        rad=18.25;u=ctr.copy()
        for j in range(6):
            d=side-u;l=np.linalg.norm(d,axis=1)
            err=l-rad
            H=np.c_[d/l[:,None],np.ones(len(l))]
            w=1./(1.+(err/.45)**2)
            Q=(H.T*w)@H
            # Known circular cross section; regularise radius if much of
            # the cylinder is behind the fingers.
            Q[2,2]+=.1*len(l)
            Q[:2,:2]+=np.eye(2)*.002*len(l)
            rhs=(H.T*w)@err
            rhs[2]+=.1*len(l)*(18.25-rad)
            change=np.linalg.solve(Q,rhs)
            u+=change[:2];rad+=change[2]
        ctr=u
    apex=np.r_[ctr,ctr@h[:2]+h[2]]-30.31*n
    if np.linalg.norm(apex[:2])>3. or abs(apex[2])>2.:return None
    err=np.linalg.norm(side-u,axis=1)-rad
    cov=np.linalg.inv(M)*s*s
    return dict(point=apex.tolist(),normal=n.tolist(),count=len(xyz),noise_mm=float(s),
                axis_dispersion_deg=float(np.degrees(np.sqrt(cov[0,0]+cov[1,1]))),
                profile_mm=float(rad),profile_mad_mm=float(np.median(abs(err))))
def estimate(registered):
    pair=[face(read(*f))for f in registered]
    # After lifting the hand alone bears the cable. A supported pose is
    # not an extra identical unbiased observation of this inclination.
    if not pair[-1]:return np.array([0.,0.,-.5]),np.array([0.,0.,1.]),pair
    a=pair[-1]
    return np.array(a['point']),np.array(a['normal']),pair
def upright(n):
    v=np.cross([0.,0.,1.],n)
    K=np.array([[0.,-v[2],v[1]],[v[2],0.,-v[0]],[-v[1],v[0],0.]])
    return np.eye(3)+K+(K@K)/(1.+n[2])
def transport(w,proof):
    from .pair import planner
    from .route import CENTER,pose
    a=proof['measured_axis'][-1]
    T=tf(a['point'],upright(np.array(a['normal'])))if a else tf([0.,0.,-.5])
    S=CENTER@pose([*w['center'],*w['tilt'],0.])
    W=S@tf([0.,0.,3.])@inv(T)@flip
    sol=planner().solve(W,views=1,detailed=True)
    return sol,H_B@flip@T

def refine_surface(points,guess):
    """Two concentric back planes. Occluded holes have a long negative tail."""
    if guess is None:return None
    p=np.array(guess['point']);n=np.array(guess['normal'])
    centroid=p+30.31*n
    r=np.linalg.norm(points[:,:2]-centroid[:2],axis=1)
    band=((r>8.6)&(r<15.28))|((r>16.12)&(r<17.32))
    ok=band&(points[:,2]>27.)&(points[:,2]<33.)
    selected=points[ok]
    if len(selected)<200:return None
    A=np.c_[selected[:,:2]-centroid[:2],np.ones(len(selected))]
    z=selected[:,2]+(-0.364000)*(r[ok]>16.)
    h=np.r_[-n[:2]/n[2],centroid[2]]
    for _ in range(8):
        e=z-A@h
        s=max(.12,1.4826*np.median(abs(e-np.median(e))))
        weights=np.where(e<0,.45,1.)/(1.+(e/(2.*s))**2)
        X=A.T*weights;M=X@A
        if np.linalg.cond(M)>1e4:return None
        h=np.linalg.solve(M,X@z)
    tip=np.r_[-h[:2],1.]
    tip/=np.linalg.norm(tip)
    if tip[2]<np.cos(np.radians(6.)) or s>.7:return None
    apex=np.r_[centroid[:2],h[2]]-30.31*tip
    return dict(normal=tip.tolist(),point=apex.tolist(),scale_mm=s,pixels=len(A))

def observe_axis(images):
    # Separate mechanical motion from a common local camera bias.
    from .registration import offset
    from .camera import mask,hand_links
    from .proof import fk
    def hand(tile,calib,s):return mask(tile,calib,hand_links(s))
    shifts=[offset(z,r,c,fk(q),hand)for z,r,c,q in images]
    valid=[v for v in shifts if v is not None]
    if len(valid)<len(images)//2+1:return None
    bias=np.median(valid,axis=0)
    if np.median(np.linalg.norm(np.array(valid)-bias,axis=1))>.35:return None
    P=[]
    for z,r,c,q in images:
        v=c.copy();v[:3,3]+=bias
        P.append(read(z,r,v,q))
    cloud=np.concatenate(P)
    guess=face(cloud)
    fitted=refine_surface(cloud,guess)
    if fitted is None:return None
    # Mitigate angle-dependent shadow bias by retaining a separate fit on
    # the inner disk. The estimates share calibration and never count as
    # independent samples.
    axis=.5*(np.array(fitted['normal'])+guess['normal'])
    axis/=np.linalg.norm(axis)
    xyz=.5*(np.array(fitted['point'])+guess['point'])
    return dict(normal=axis.tolist(),point=xyz.tolist(),common_mm=bias.tolist(),
                dielectric=guess,biplane=fitted)

def predict(w,record,after,interval):
    # Finite-difference angular velocity in the gripper frame, over a
    # sustained grasp. Dampen short baselines. The shell rotates around
    # the gripping zone, not around the back-plane centre.
    from .route import CENTER,pose
    p0=record['measured_axis'][-1]
    xyz=np.array(after['point'])
    n=np.array(after['normal'])
    if p0 is not None:
        # Predict to the first guide touch. 3 mm approach, including tare.
        tau=3./.38+(3.7-1.6)/.28-1.6/.38
        delta=n-np.array(p0['normal'])
        extra=delta*min(1.,tau/max(interval,1.))
        # A single extrapolation may shift the perimeter by at most 1/2
        # chamfer height. Any remaining tilt must be resolved by contact.
        extra*=min(1.,.381/(2.*17.83715*max(1.e-8,np.linalg.norm(extra))))
        n+=extra;n/=np.linalg.norm(n)
        xyz-=5.*extra
    S=CENTER@pose([*w['center'],*w['tilt'],0.])
    T=tf(xyz,upright(n))
    return S@tf([0.,0.,3.])@inv(T)@flip,H_B@flip@T

def relative_fixture(image,registration):
    """Locate the outer circular silhouette without sensing the key azimuth.

    On the far side a ray crossing the outer boundary misses the lip
    entirely. On the near side the same ray can see the cylindrical wall,
    causing a systematic displacement if both are treated as a sharp edge.
    Work in the fitted rim plane, test the far edge and exclude missing data.
    """
    from .route import CENTER,pose
    from .pair import rim
    from .estimate import Reject
    z,dirs,calib=image
    T=inv(CENTER)@calib
    T[:3,3]+=np.array(registration)
    try:coarse=rim(z,dirs,T)
    except Reject:return None
    ctr=np.array(coarse['center']);n=pose([0.,0.,0.,*coarse['tilt'],0.])[:3,2]
    v=dirs@T[:3,:3].T;eye=T[:3,3]
    den=v@n;crossing=((ctr-eye)@n)/den
    plane=eye+v*crossing[...,None]
    height=(z-crossing)*den
    # Mean radial distance to the projected edges of
    # the current rim. This has no dependence on the angle of a vertex.
    radius=19.56741505964382
    for spread in [.18,.14,.08,.05,.04]:
        unit=plane-ctr
        rho=np.linalg.norm(unit,axis=2)
        unit/=np.maximum(rho[...,None],.01)
        good=((unit@(eye-ctr))<0.)&(abs(rho-radius)<min(.5,5*spread))&np.isfinite(z)
        if good.sum()<32:return None
        # Taper begins 0.381 mm below the plane, outer rear face is
        # deeper. Use only pixels close to the outer circumference.
        hit=height[good]>-.70
        if min(sum(hit),sum(~hit))<8:return None
        prob=1./(1.+np.exp((rho[good]-radius)/spread))
        J=unit[good,:2];W=prob*(1.-prob)
        F=J.T@(W[:,None]*J)
        if np.linalg.eigvalsh(F)[0]<.05*W.sum():return None
        delta=np.linalg.solve(F,spread*J.T@(hit-prob))
        if np.linalg.norm(delta)>.5:return None
        ctr[:2]+=delta;ctr[2]-=delta@n[:2]/n[2]
    return dict(center=ctr.tolist(),tilt=coarse['tilt'],n=int(good.sum()),
                residual=coarse['residual'],initial=coarse['center'])
