"""Use an already installed depth imager through the open space between
digits. No mesh labels, cable state, socket pose or key angle reach the fit."""
from __future__ import annotations
import numpy as np
from scipy.ndimage import minimum_filter
from twin.arm import G,H_B,flip,tf,inv
from twin import proof,rays,camera
from twin.dynamics import frame

def measure(qpos,wire,i,condition):
    # Optical forward model only. A single exposure in the initial one
    # second dwell; propagation and processing may take the entire dwell.
    x=object.__new__(proof.View)
    x.q=proof.encode(qpos)
    nominal=frame(proof.fk(x.q),'frozen_hand')@H_B@flip
    x.tile=tile=rays.Tile(inv(nominal@tf([0.,0.,120.]))@G,78.)
    tile.T=G
    plate=(200.-G[2,3])/(tile.dirs@G[2,:3])
    x.cover=np.minimum(camera.shadow(tile,G,proof.fk(qpos),False),plate)
    depth=x.draw(proof.payload(qpos),True,material=wire)
    z,r,c,q=x.capture(depth,i,11,condition)
    return dict(depth=z,rays=r,matrix=c,encoder=q)

def cloud(camera_packet,bias,whole=False):
    from types import SimpleNamespace
    p=camera_packet
    T=p['matrix'].copy();T[:3,3]+=bias
    z=p['depth'];directions=p['rays'];enc=p['encoder']
    assert len(enc)==15
    d=proof.fk(enc)
    W=frame(d,'frozen_hand')@H_B@flip
    tile=SimpleNamespace(shape=z.shape,dirs=directions)
    robot=camera.shadow(tile,T,d,False)
    ok=np.isfinite(z)&(z+1.3<minimum_filter(robot,3))
    points=(((directions[ok]@T[:3,:3].T)*z[ok,None]+T[:3,3])-W[:3,3])@W[:3,:3]
    rho=np.linalg.norm(points[:,:2],axis=1)
    part=(points[:,2]>87.)&(points[:,2]<151.)&(rho>=12.)&(rho<78.)
    return (points if whole else points[part]),W

def bearing(packet,bias):
    """Fit a short circular tube, eliminating the one-sided visibility bias.
    Parametrize the centreline by height z. Orthogonal distances are
    measured in planes normal to the local tangent, not in the image."""
    P,W=cloud(packet,bias)
    R=3.5 # 32-core jacket radius in the nominal bill of materials (mm)
    if len(P)<90:return None
    angle=np.degrees(np.arctan2(P[:,1],P[:,0]))
    valid=(P[:,2]>97.) & (P[:,2]<141.) & (abs(angle-30.)<85.)
    Q=P[valid]
    if len(Q)<75:return None
    base=np.median(angle[valid])
    Q=Q[abs(angle[valid]-base)<20.]
    if len(Q)<75:return None
    distances=np.linalg.norm(Q[:,:2],axis=1)
    if np.median(distances)>55. or np.ptp(Q[:,2])<2.*R:
        # If near-horizontal or cropped, a graph over z is ill-conditioned.
        # Use the visible sector at the far phalanx. Include an additional
        # radius and the camera-to-hand spatial tolerance in its half-width.
        radial=float(np.median(distances))
        span=np.linalg.norm(np.percentile(Q,95,axis=0)-np.percentile(Q,5,axis=0))
        if span<2.*R or radial<=2.*R:return None
        a,b=np.percentile(np.degrees(np.arctan2(Q[:,1],Q[:,0])),[5.,95.])
        err=.5*(b-a)+np.rad2deg(np.arcsin((R+1.)/radial))
        if err>=30.:return None
        return dict(relative_deg=.5*(a+b)-30.,visible=len(Q),method="visible_sector",
                    radius_mm=radial,height_mm=float(np.median(Q[:,2])),
                    sector_half_deg=float(err),heading_change_deg_mm=0.)
    eye=(packet["matrix"][:3,3]+bias-W[:3,3])@W[:3,:3]
    h=np.median(Q[:,2])
    z=Q[:,2]-h
    A=np.c_[np.ones(len(z)),z]
    X=Q[:,:2]
    U=np.linalg.lstsq(A,X,rcond=None)[0]
    t=np.r_[U[1],1.];t/=np.linalg.norm(t)
    ray=eye-np.r_[U[0],h]
    normal=ray-t*(t@ray)
    if np.linalg.norm(normal)<1.:return None
    normal/=np.linalg.norm(normal)
    U[0]-=(np.pi*.25*R)*(normal[:2]-U[1]*normal[2])
    u0=U.copy()
    # Damped Gauss-Newton on perpendicular line distances. The bending
    # curve over one short patch is approximated by a line. Limit extrapolation.
    for _ in range(10):
        B=np.eye(2)-np.outer(U[1],U[1])/(1.+U[1]@U[1])
        d=X-A@U
        r=np.sqrt(np.sum(d*(d@B),axis=1))
        perp=(d@B)/np.maximum(.01,r[:,None])
        e=r-R
        s=np.clip(1.4826*np.median(abs(e-np.median(e))),.25,1.5)
        w=1./(1.+(e/(2*s))**2)
        J=np.c_[perp,perp*(z+perp@U[1]*r)[:,None]]
        H=J.T*w
        prior=.01*len(z)*np.array([1.,1.,16.,16.])
        change=np.linalg.solve(H@J+np.diag(prior),H@e+prior*(u0-U).ravel())
        U+=change.reshape(2,2)
    reject=np.median(abs(e))
    if reject>1.5 or np.linalg.norm(U[0]-u0[0])>2.*R:return None
    # Centre at the swept radius of the middle phalanx. Clip to observed
    # support if occlusion hid that end of the jacket.
    height=np.clip(118.,Q[:,2].min(),Q[:,2].max())
    x,y=U[0]+(height-h)*U[1]
    if not 15.<np.hypot(x,y)<70.:return None
    return dict(relative_deg=np.degrees(np.arctan2(y,x))-30.,visible=len(Q),method='tube',
                radius_mm=np.hypot(x,y),height_mm=float(height),residual_mm=reject,
                heading_change_deg_mm=np.degrees((x*U[1,1]-y*U[1,0])/(x*x+y*y)))

"""Use only a cropped view of the emerging 7 mm jacket, measured in the
same hand frame. No dependence on the simulated cable state or its marker."""
def near_bearing(points,eye):
    from scipy.optimize import least_squares
    import numpy as np
    # Assume the given 32-wire jacket and ignore wrinkled fan and boot.
    # Fit the projected section in narrow height bins. A one-sided
    # point cloud is biased toward the camera by about one jacket radius.
    radius=3.5
    xy=points[:,:2];h=points[:,2]
    rho=np.linalg.norm(xy,axis=1)
    use=(h>56.)&(h<97.)&(rho<32.)
    if use.sum()<150:return None
    samples=[]
    for z in np.arange(59.,98.,3.):
        v=xy[use&(np.abs(h-z)<1.5)]
        if len(v)<20:continue
        n=eye[:2]-np.median(v,axis=0)
        if np.linalg.norm(n)<1.:continue
        seed=np.median(v,axis=0)-n*(np.pi*radius/(4.*np.linalg.norm(n)))
        def model(u):return np.linalg.norm(u-v,axis=1)-radius
        fit=least_squares(model,seed,loss='soft_l1',f_scale=.3,max_nfev=20)
        axes=np.linalg.svd(fit.jac,compute_uv=False)
        residual=np.median(abs(fit.fun))
        if axes[-1]<1. or residual>.65 or np.linalg.norm(fit.x-seed)>radius:continue
        samples.append([z,*fit.x,residual,len(v)])
    if len(samples)<6:return None
    data=np.array(samples)
    # A free intercept accounts for the tilt and lateral displacement of
    # the body. Extrapolate the tangent, not the angle from the optical axis.
    last=data[-1,0];d=data[data[:,0]>=last-15.]
    if len(d)<5 or np.ptp(d[:,0])<12. or last<80.:return None
    A=np.c_[np.ones(len(d)),d[:,0]-last]
    coef=np.linalg.lstsq(A,d[:,1:3],rcond=None)[0]
    noise=np.linalg.norm(d[:,1:3]-A@coef,axis=1)
    slope=np.linalg.norm(coef[1]);v=coef[0]
    if max(noise)>.95 or slope<.12 or slope>1.5 or v@coef[1]<=0:return None
    # Two projections at the first intermediate phalanx. Local tangent
    # continuation and a further one tangent-length under increasing bend.
    end=118.-last
    yy=np.array([v+coef[1]*end,v+2.*coef[1]*end])
    xy_dist=np.linalg.norm(yy,axis=1)
    if min(xy_dist)<15. or max(xy_dist)>85.:return None
    headings=np.degrees(np.arctan2(yy[:,1],yy[:,0]))
    if np.max(abs(headings-30.))>60.:return None
    err=np.median(d[:,3])+max(noise)
    bound=(radius+1.+err*(1.+end/np.ptp(d[:,0])))/np.min(xy_dist)
    if bound>=1.:return None
    delta=.5*np.ptp(headings)+np.degrees(np.arcsin(bound))
    if delta>=30.:return None
    return dict(relative_deg=float(np.mean(headings)-30.),visible=int(np.sum(d[:,-1])),method='boot_tangent',
          height_mm=float(last),radius_mm=float(np.min(xy_dist)),residual_mm=float(err),
          sector_half_deg=float(delta),heading_change_deg_mm=0.,samples=int(len(d)),slope=float(slope))

def steering(packet,bias,estimated_tool,entry_tilt):
    """Controller input contract. No case ID, object pose or scene parameters."""
    from scipy.spatial.transform import Rotation
    observation=bearing(packet,np.array(bias))
    if observation is None:
        pts,W=cloud(packet,np.array(bias),whole=True)
        eye=(packet['matrix'][:3,3]+np.asarray(bias)-W[:3,3])@W[:3,:3]
        observation=near_bearing(pts,eye)
    # Estimate the body centre relative to the open hand when the virtual
    # tool changes. Keep insertion depth compliant and leave yaw unobserved.
    T=inv(H_B@flip)@estimated_tool
    t=Rotation.from_matrix(T[:3,:3]).as_euler('XYZ')
    target=np.r_[T[:2,3],t[:2],-np.array(entry_tilt)]
    if observation is None:return dict(observed=False,parameters=[0.,0.,*target.tolist()])
    mid=observation['relative_deg']
    # Minimax of the two clearance angles over a 25 mm-high phalanx band.
    # At a partially observed edge limit extrapolation to that same band.
    correction=np.clip(118.-observation['height_mm'],-12.5,12.5)
    mid+=correction*observation['heading_change_deg_mm']
    if observation['method']=='boot_tangent':
        from twin.arm import pars
        lo,hi=pars['chain'][6]['soft']
        q7=float(packet['encoder'][6])
        # Preserve the four-degree arm reserve. The CAD check gives about
        # 50 degrees to the first lateral structure at the phalanx.
        # Account for sleeve width in the geometric bearing interval.
        half=min(28.,48.-observation['sector_half_deg'])
        left=max(mid-half,4.-float(np.rad2deg(hi-q7)))
        right=min(mid+half,float(np.rad2deg(q7-lo))-4.)
        if right-left<2.*(5.5+3.75):return dict(observed=False,parameters=[0.,0.,*target.tolist()])
        # Keep unused room on the side closest to the limiting
        # rotation of joint seven. No extra cable or pose observations.
        bias=float(left>mid-half)-float(right<mid+half)
        return dict(observed=True,measurement=observation,approved_deg=[left,right],retreat_direction=bias,
              parameters=[2.,float(np.deg2rad(.5*(left+right))),*target.tolist(),float(right-left),bias])
    return dict(observed=True,measurement=observation,
                parameters=[1.,float(np.deg2rad(mid)),*target.tolist()])

def steering_for(packet,source):
    import json
    with (source.parent/'pickup'/'prefix.json').open()as f:
        data=json.load(f)['observations']
    bias=(data.get('hover_axis') or {}).get('common_mm',[0.,0.,0.])
    with np.load(source/'packets.npz')as tap:
        tilt=tap['samples'][-1,6:8]
    return steering(packet,bias,np.array(data['observer_transform']),tilt)

def capture(qpos,wire,source,dest):
    import json
    with (source.parent/'pickup'/'prefix.json').open()as f:
        case=json.load(f)['request']
    packet=measure(qpos,wire,case['index'],case['condition'])
    np.savez_compressed(dest/'cable_image.npz',**packet)
    return steering_for(packet,source)
