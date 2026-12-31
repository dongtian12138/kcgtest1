"""An exterior-only depth registration experiment. Solve nuisance translation
using the same camera view before estimating the clocking of the coupling
nut. Clockwise orientation is periodic. Fitted shifts are not axial feed.
No force, assignment mask, mating key or true pose is supplied to the fit.
"""
import numpy as np,math
from 后环测高 import measure
def angle(raw,empty,center,axes,length,fit_rim,rays):
    depth,dirs,reported=raw
    back=measure(empty,raw,center,length,fit_rim)
    if 'rear_center_mm'not in back:return dict(why=back['why'])
    xf=np.linalg.inv(center@axes)@reported
    hint=back['rear_center_mm']-length-.5
    finite=np.isfinite(depth)
    pt=dirs[finite]@xf[:3,:3].T*depth[finite,None]+xf[:3,3]
    r=np.linalg.norm(pt[:,:2],axis=1)
    mask=(r>20.8)&(r<24.8)&(pt[:,2]>hint+4.)&(pt[:,2]<hint+24.)
    indices=np.flatnonzero(finite)[mask];y=depth[finite][mask];xy=pt[mask,:2]
    if len(y)<90:return dict(why='narrow aperture')
    tile=object.__new__(rays.Tile);tile.dirs=dirs
    shape=rays.usd('nut');template=xf.copy()
    def predict(q,theta,idx):
        c=math.cos(math.radians(theta));s=math.sin(math.radians(theta))
        rotation=np.array([[c,-s,0.],[-s,-c,0.],[0.,0.,-1.]])
        template[:3,:3]=rotation@xf[:3,:3]
        template[:3,3]=rotation@(xf[:3,3]-np.array([q[0],q[1],hint+q[2]]))
        return shape.depth(tile,template,indices[idx])
    def score(q,theta,idx,width=1.2):
        a=np.abs(predict(q,theta,idx)-y[idx])
        return float(np.sum(np.minimum(width,a)**2))
    # A broad search supplies an initial exterior slot, not the final answer.
    q=np.zeros(3);small=slice(None,None,max(1,len(y)//1250))
    phases=np.arange(0.,45.,1.)
    theta=min(phases,key=lambda t:score(q,t,small))
    for step in (.4,.2,.1,.05,.025):
        for j in [2,0,1]:
            u=np.zeros(3);u[j]=step
            q=min((q,q-u,q+u),key=lambda x:score(x,theta,small,max(.65,3.*step)))
        if step in (.4,.1):
            angles=theta+np.arange(-3.,3.1,.5)
            theta=min(angles,key=lambda t:score(q,t,small))
    full=slice(None);phases=np.arange(0.,45.,.5)
    estimates=np.array([predict(q,x,full)for x in phases])
    width=np.ptp(np.minimum(10000.,estimates),axis=0)
    use=(width>.6)&(np.min(np.abs(estimates-y),axis=0)<1.)
    if np.sum(use)<80:return dict(why='unresolved sleeve')
    penalty=np.minimum(1.2,np.abs(estimates[:,use]-y[use]))**2
    residual=penalty.sum(axis=1);phi=float(phases[residual.argmin()])
    labels=np.floor((np.arctan2(xy[use,1],xy[use,0])+np.pi)*6/np.pi).astype(int)
    deviations=[]
    for group in np.unique(labels):
        if (labels!=group).sum()<40:continue
        i=np.argmin(np.sum(penalty[:,labels!=group],axis=1))
        deviations.append(abs(float((phases[i]-phi+22.5)%45.-22.5)))
    if len(deviations)<3:return dict(why='inadequate support')
    return dict(why='measured',angle=phi,roll=float(np.rad2deg(np.arctan2(xf[1,0],xf[0,0]))),
        trim_shift_mm=q.tolist(),rays=int(use.sum()),sector_delta=max(deviations),support=len(deviations),
        trimmed_error=float(residual.min()/use.sum()))
