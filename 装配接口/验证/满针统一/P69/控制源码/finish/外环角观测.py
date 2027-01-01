"""Fit the outer coupling ring solely from noisy depth. No simulator
objects, key angle, tooth state, force records, or scored outputs.
Angles are periodic modulo 45 degrees, positive for palm in ring frame.
"""
from types import SimpleNamespace
import numpy as np
import math
def period(a):return (a+22.5)%45.-22.5
def rotz(a):
    c,s=math.cos(math.radians(a)),math.sin(math.radians(a))
    return np.array([[c,-s,0],[s,c,0],[0,0,1.]])
def base(empty,ref,fit,handcam,wrist):
    depth,rays,T=empty
    local=np.linalg.inv(ref)@T
    ok=np.isfinite(depth)&(depth>20)&(depth<10000)
    points=(rays[ok]@local[:3,:3].T)*depth[ok,None]+local[:3,3]
    origin,A,_,_=fit(points,True)
    z=-ref[:3,:3]@A[:,2]
    H=wrist[2]@np.linalg.inv(handcam)
    y=np.cross(z,H[:3,0]);y/=np.linalg.norm(y)
    X=np.eye(4);X[:3,:3]=np.column_stack((np.cross(y,z),y,z))
    X[:3,3]=ref[:3,:3]@origin+ref[:3,3]
    return X
def densest(x,width):
    if len(x)<24:raise ValueError('no front support')
    a=np.sort(x)
    n=np.searchsorted(a,a+width)-np.arange(len(x));i=int(n.argmax());m=a[i]+width*.5
    if n[i]<20:raise ValueError('weak rear lip')
    for repeat in range(3):
        good=np.abs(a-m)<width/2
        if good.sum()<20:raise ValueError('weak layer')
        m=np.median(a[good])
    return m

def prepare(image,X,noise):
    z,rays,T=image
    good=np.isfinite(z)&(z>20)&(z<10000)
    M=np.linalg.inv(X)@T
    xyz=(rays[good]@M[:3,:3].T)*z[good,None]+M[:3,3]
    r=np.hypot(xyz[:,0],xyz[:,1])
    # Median plane on the stationary rear insulator. Use the annular
    # metal end face separately. The axial float is not a fixed offset.
    zz=-xyz[:,2]
    band=(r>8.8)&(r<15.1)&(zz>12.5)&(zz<20.)
    rear=densest(zz[band],max(.66,4.*noise))
    lip=(r>=22.05)&(r<23.55)&(np.abs(zz-(rear-8.08))<1.65)
    z0=densest(zz[lip],max(.60,3.*noise)); x0=y0=0.
    # Match the round back cylinder, away from both chamfers.
    wall=(zz>z0-5.)&(zz<z0-1.)&(abs(r-23.36)<1.75)
    if wall.sum()<50:raise ValueError('no back cylinder')
    pts=xyz[wall,:2];center=np.zeros(2)
    for width in (1.35,1.,.75,.5,.4,.35,.35):
        u=pts-center;l=np.hypot(u[:,0],u[:,1]);d=l-23.36
        A=u/np.maximum(.01,l[:,None]);w=1./(1.+(d/max(width,noise))**2)**2
        if w.sum()<28:raise ValueError('weak cylinder')
        step=np.linalg.solve((A.T*w)@A+np.eye(2)*.5,(A.T*w)@d)
        center+=step
    r=np.linalg.norm(xyz[:,:2]-center,axis=1)
    lip=(r>22.10)&(r<23.28)&(abs(zz-z0)<.9)
    if lip.sum()>60:z0=densest(zz[lip],max(.65,4.*noise))
    c=np.r_[center,22.765-z0]
    # Keep measurements only in the axial and radial extent of the
    # textured band, including possible recesses and self-occlusion.
    s=c[2]-xyz[:,2]-.525
    gate=(r>21.7)&(r<24.65)&(s>5.25)&(s<16.65)
    if gate.sum()<30:raise ValueError('no exposed scallop')
    M[:3,3]-=c
    return SimpleNamespace(tile=SimpleNamespace(dirs=rays[good][gate]),T=M,depth=z[good][gate],
          fit=c.tolist(),rear=rear,score=float(np.median(np.abs(d))),n=int(gate.sum()))
def sweep(a,mesh,angles,sd):
    def render(y):
        f=a.T.copy();f[:3,:]=rotz(y)@a.T[:3,:]
        return mesh.depth(a.tile,f,np.arange(a.n))
    z=np.array([render(y)for y in angles])
    delta=z-a.depth
    q=1./(1.+(delta/max(.38,sd*1.7))**2)
    return q.mean(1)
def infer(empty,imgs,ref,fit,handcam,mesh,noise=.15):
    X=base(empty,ref,fit,handcam,imgs['wrist'])
    views={};samples={};angles=np.arange(0.,45.,.25)
    for name,image in imgs.items():
        try:d=prepare(image,X,noise)
        except (np.linalg.LinAlgError,ValueError)as err:
            views[name]=dict(reason=str(err));continue
        q=sweep(d,mesh,angles,noise)
        samples[name]=q
        views[name]=dict(samples=d.n,fit=d.fit,residual=d.score,angle=float(angles[q.argmax()]),peak=float(q.max()),
                         contrast=float(q.max()-q[abs(period(angles-angles[q.argmax()]))>3.].max()))
    if not samples:return dict(views=views,valid=False,reason='no view')
    q=np.mean(list(samples.values()),axis=0)
    peak=int(q.argmax());angle=angles[peak]
    contrast=float(q[peak]-q[abs(period(angles-angle))>3.].max())
    return dict(views=views,phase=float(angle),peak=float(q.max()),contrast=contrast,valid=True)
