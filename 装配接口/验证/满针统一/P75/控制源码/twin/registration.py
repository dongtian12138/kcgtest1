"""Estimate the *common* near-field offset of the two proof-lift images.
At a single working depth camera translation, orientation and lens errors are
not separable. Register to the visible hand surface from the encoder FK only.
Do not use any point of the unknown plug as a registration landmark.
"""
from types import SimpleNamespace
import numpy as np
from scipy.spatial import cKDTree

def offset(z,dirs,calib,fk,hand_model):
    tile=SimpleNamespace(dirs=dirs,shape=z.shape)
    # Expected hand at measured joint angles. The renderer provides no object labels.
    pred=hand_model(tile,calib,fk)
    r=dirs@calib[:3,:3].T
    # Estimate normals on continuous patches. Reject self-occluding silhouettes.
    surf=r*np.where(np.isfinite(pred),pred,np.nan)[...,None]
    dv,du=np.gradient(surf,axis=(0,1))
    n=np.cross(du,dv)
    use=(np.isfinite(surf).all(2)&np.isfinite(n).all(2)&(np.linalg.norm(du,axis=2)<1.6)&
         (np.linalg.norm(dv,axis=2)<1.6)&(np.linalg.norm(n,axis=2)>1.e-5))
    if use.sum()<200:return None
    model=surf[use]
    normals=n[use];normals/=np.linalg.norm(normals,axis=1,keepdims=True)
    idx=cKDTree(model)
    seen=np.isfinite(z)
    cloud=r[seen]*z[seen,None]
    # Search only in a small neighborhood of the known links. No unknown shell CAD in the fit.
    dist,_=idx.query(cloud,distance_upper_bound=4.)
    good=cloud[np.isfinite(dist)]
    if len(good)<200:return None
    delta=np.zeros(3)
    for _ in range(7):
        v=good+delta
        dist,j=idx.query(v,distance_upper_bound=2.5)
        ok=np.isfinite(dist)
        if ok.sum()<200:return None
        j=j[ok];A=normals[j];e=np.sum((model[j]-v[ok])*A,axis=1)
        width=max(.15,1.4826*np.median(abs(e-np.median(e))))
        w=1./(1.+(e/(2*width))**2)
        M=(A.T*w)@A
        if np.linalg.eigvalsh(M)[0]<.02*w.sum():return None
        delta+=np.linalg.solve(M,(A.T*w)@e)
        if np.linalg.norm(delta)>3.5:return None
    if np.median(abs(e))>.45:return None
    return delta

def register(frames,fk,hand_model):
    shifts=[offset(z,r,c,fk(q),hand_model) for z,r,c,q in frames]
    if any(u is None for u in shifts)or np.linalg.norm(shifts[0]-shifts[1])>.35:
        return frames,None
    # Same correction in both views, preserving measured slip during the actual lift.
    bias=.5*(shifts[0]+shifts[1]);out=[]
    for z,r,c,q in frames:
        h=c.copy();h[:3,3]+=bias;out.append((z,r,h,q))
    return out,bias
