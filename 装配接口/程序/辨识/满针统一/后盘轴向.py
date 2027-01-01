"""Estimate plug inclination from the rear insulator via the existing
two depth feeds. Exclude the fanout and all keys. No state variables."""
import numpy as np
from 外环角观测 import base
def plane(image,X,noise):
    z,rays,T=image
    ok=np.isfinite(z)&(z>20.)&(z<10000.)
    B=np.linalg.inv(X)@T
    xyz=(rays[ok]@B[:3,:3].T)*z[ok,None]+B[:3,3]
    r=np.hypot(xyz[:,0],xyz[:,1])
    # The axial band is deliberately wider than all approach poses.
    pick=(r>8.8)&(r<15.1)&(xyz[:,2]<-10.)&(xyz[:,2]>-29.)
    x,y,d=xyz[pick].T
    if len(x)<60:raise ValueError('limited insulator view')
    A=np.c_[x,y,np.ones_like(x)]
    q=np.array([0.,0.,np.median(d)])
    for s in (1.5,1.,.75,.50,.4,.35,.35):
        v=(A@q-d)/max(2.*noise,s)
        w=1./(1.+v*v)**2
        if w.sum()<50:raise ValueError('insufficient rear support')
        H=(A.T*w)@A
        q=np.linalg.solve(H,A.T@(w*d))
    residual=abs(A@q-d);sigma=float(np.median(residual))
    eig=np.linalg.eigvalsh(H[:2,:2]-np.outer(H[:2,2],H[2,:2])/H[2,2])
    if eig[0]<=0.:raise ValueError('singular rear support')
    n=X[:3,:3]@np.r_[q[:2],-1.]
    n/=np.linalg.norm(n)
    return dict(depth_mm=-q[-1],n=len(x),effective=w.sum(),normal=n.tolist(),
            residual_mm=sigma,sd_rad=float(max(noise,1.4826*sigma)/np.sqrt(eig[0])))
def estimate(empty,images,ref,fit,handcam,sd=.15):
    X=base(empty,ref,fit,handcam,images['wrist'])
    guide=-X[:3,2]
    out={}
    for k,img in images.items():
        try:out[k]=plane(img,X,sd)
        except (ValueError,np.linalg.LinAlgError)as err:out[k]=dict(reason=str(err))
    if len(out)!=2 or any('normal'not in f for f in out.values()):
        return dict(views=out,valid=False)
    a,b=[np.asarray(out[k]['normal'])for k in ('wrist','fixed')]
    delta=np.arccos(np.clip(a@b,-1.,1.))
    err=np.hypot(out['wrist']['sd_rad'],out['fixed']['sd_rad'])
    weights=np.array([1./out[k]['sd_rad']**2 for k in ('wrist','fixed')])
    normal=np.average([a,b],axis=0,weights=weights)
    normal/=np.linalg.norm(normal)
    v=np.cross(normal,guide);ang=np.arcsin(np.clip(np.linalg.norm(v),0.,1.))
    w=v*(ang/max(np.linalg.norm(v),1.e-12))
    return dict(views=out,normal=normal.tolist(),guide=guide.tolist(),toward=w.tolist(),
         gap_deg=np.degrees(delta),tilt_deg=np.degrees(ang),sigma_deg=np.degrees(err),
         valid=bool(delta<3.*err and max(p['residual_mm']for p in out.values())<2.*sd))

def aligned(empty,images,ref,fit,handcam,signal):
    """The noise model uses a 3 pixel Gaussian on its correlated
    depth component. For a broad plane the integrated correlation
    area is about 4 pi sigma^2 pixels. This gives a sensitivity
    allowance, not confidence coverage under arbitrary occlusion."""
    sd,quant,bias,loss,corr,arc,edge,shift,turn,principal,focal=signal
    try:
        result=estimate(empty,images,ref,fit,handcam,sd)
    except (ValueError,np.linalg.LinAlgError,FloatingPointError):
        return dict(usable=False,reason='unavailable reference')
    result['usable']=False
    if 'toward' not in result:return result
    eff=np.sqrt(sd*sd+quant*quant/12.+4.*np.pi*3.**2*corr*corr)
    scale=eff/max(sd,1.e-8)
    angle=np.hypot(result['sigma_deg']*scale,np.sqrt(4./3.)*turn)
    # A weak or inconsistent observation never determines a direction.
    result['allowance_deg']=3.*angle
    result['usable']=bool(result['gap_deg']<3.*angle and result['tilt_deg']>3.*angle and
              max(a['residual_mm']for a in result['views'].values())<2.*sd and
              3.*angle<np.degrees(np.arctan2(17.9705-17.837147,7.85)))
    return result
