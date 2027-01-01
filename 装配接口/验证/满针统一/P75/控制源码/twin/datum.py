"""Register the observed support normal, not the connector orientation.
Only accepts a delivered point cloud, estimated camera center and nominal fixture.
The planar datum cannot recover XY translation or camera yaw. Leave them to touch.
"""
import numpy as np

def level(xyz,eye,origin,extent):
    # Fit on the outer tray so that neither collar nor body drives this estimate.
    # Tray.plan assumes a leveled work support, the known mechanical Z datum.
    p=xyz[np.isfinite(xyz).all(-1)]-origin
    r=np.max(np.abs(p[:,:2]),axis=1)
    # The plug is inside a +/-28 mm supply box with a collar <25 mm.
    p=p[(r>=.80*extent)&(r<extent)]
    if len(p)<600:return None
    h=np.median(p[:,2])
    if abs(h)>3.:return None
    # IRLS with the observed median absolute deviation and a one-depth-bin floor.
    A=np.column_stack([p[:,:2],np.ones(len(p))]);coef=np.array([0.,0.,h])
    for _ in range(6):
        err=p[:,2]-A@coef
        scale=max(.10,1.4826*np.median(abs(err-np.median(err))))
        w=(1.+(err/(2.*scale))**2)**-1
        X=A.T*w
        try:coef=np.linalg.solve(X@A,X@p[:,2])
        except np.linalg.LinAlgError:return None
    residual=p[:,2]-A@coef
    tilt=np.linalg.norm(coef[:2])
    if (np.median(np.abs(residual))>.5 or abs(coef[2])>3.
            or tilt*extent>1.7 or not np.isfinite(coef).all()):return None
    n=np.r_[-coef[:2],1.]
    n/=np.linalg.norm(n)
    # Minimum rotation around the estimated eye which makes the tray horizontal.
    # No ground-truth extrinsics. The unobservable in-plane rotation stays free.
    v=np.cross(n,[0.,0.,1.])
    K=np.array([[0.,-v[2],v[1]],[v[2],0.,-v[0]],[-v[1],v[0],0.]])
    R=np.eye(3)+K+K@K/(1.+n[2])
    # Height is expressed relative to the fitted plane rather than an absolute reading.
    datum=((origin+np.array([0.,0.,coef[2]])-eye)@R.T+eye)[2]
    cloud=(xyz-eye)@R.T+eye
    cloud[...,2]+=origin[2]-datum
    return cloud,coef,float(np.median(abs(residual)))
