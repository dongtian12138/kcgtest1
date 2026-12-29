"""Conforming constant-angle slicing in the unwrapped helix coordinates.
No triangles span the tooth flank break, first cut or rear relief.
"""
import math
from itertools import product
from pathlib import Path
import numpy as np
from .helix import rotate,NUM,P,h

def corners(item):
    # Index = binary radius, flank, axial end
    xyz=[]
    for high,plus,last in product(range(2),repeat=3):
        r=(item.minor,item.major)[high]
        q=(2*plus-1)*item.width(r)
        z=item.zhi(r,q) if last else item.zlo(r)
        xyz.append([z-q-item.phase,r,z])
    return np.array(xyz)

def flatfaces(t):
    v=corners(t)
    allfaces=[]
    for i in (1,2,4):
        j,k=[p for p in (1,2,4) if p!=i]
        for b in [0,i]:
            y=v[[b,b+j,b+j+k,b+k]]
            if np.dot(np.cross(y[1]-y[0],y[2]-y[0]),y.mean(0)-v.mean(0))>0:y=y[::-1]
            allfaces.append(y)
    return np.array(allfaces)

def slice_tooth(item,step_deg=1.0,full=True):
    # Every face gets the same angle planes.  Interpolate in x=h*theta before mapping to XYZ.
    patch=flatfaces(item)
    xcorners=np.unique(np.round(patch[:,:,0].ravel(),11))
    step=math.radians(step_deg)*h
    samples=np.concatenate([np.linspace(x,y,math.ceil((y-x)/step),endpoint=False)
            for x,y in zip(xcorners,xcorners[1:])]+[xcorners[-1:]])
    verts=[];tris=[];cache={}
    def pt(p):
        key=tuple(np.round(p,9))
        if key not in cache:
            cache[key]=len(verts);verts.append(p.copy())
        return cache[key]
    for p in patch:
        lo=p[:,0].min();hi=p[:,0].max()
        normal=np.cross(p[1]-p[0],p[2]-p[0]);normal/=np.linalg.norm(normal)
        tang=np.array([1.,0.,0.]);side=np.cross(normal,tang)
        if hi-lo<1.e-10:
            a,b,c,d=[pt(v) for v in p];tris.extend([[a,b,c],[a,c,d]])
            continue
        prev=None
        for x in samples[(samples>=lo-1e-10)&(samples<=hi+1e-10)]:
            points=[]
            for a,b in zip(p,np.roll(p,-1,axis=0)):
                if abs(a[0]-x)<1.e-9:points.append(a)
                elif (a[0]-x)*(b[0]-x)<0 and abs(b[0]-x)>1.e-9:
                    points.append(a+(b-a)*((x-a[0])/(b[0]-a[0])))
            assert points and len(points)<=2,(points,x)
            inds=[pt(v) for v in sorted(points,key=lambda v:float(v@side))]
            cur=inds[0],inds[-1]
            if prev is not None:
                a,d=prev;b,c=cur
                if a!=b and b!=c and a!=c:tris.append([a,b,c])
                if a!=c and c!=d and a!=d:tris.append([a,c,d])
            prev=cur
    x,r,z=np.array(verts).T;theta=x/h
    v=np.column_stack([r*np.cos(theta),r*np.sin(theta),z])
    f=np.array(tris,dtype=np.int32)
    if full:
        f=np.concatenate([f+j*len(v) for j in range(NUM)])
        v=np.concatenate([rotate(v,j*2*math.pi/NUM) for j in range(NUM)])
    return np.ascontiguousarray(v),np.ascontiguousarray(f)

def write_pair(filename,surfaces):
    """Compatible mesh encoding. Ring-only file frame faces the other way (Rx(pi)).
    Geometry is for tooth-to-tooth contact only. The shoulder/guide/bearing are separate.
    """
    with Path(filename).open('wb') as fp:
        for i,(v,f) in enumerate(surfaces):
            if i:v=v*[1,-1,-1]
            np.array([len(v),len(f)],dtype='<i4').tofile(fp)
            v.astype('<f8').tofile(fp)
            f.astype('<i4').tofile(fp)
def read_pair(filename):
    with Path(filename).open('rb') as fp:
        for i in range(2):
            n,m=np.fromfile(fp,'<i4',2)
            v=np.fromfile(fp,'<f8',3*n).reshape(-1,3)
            f=np.fromfile(fp,'<i4',3*m).reshape(-1,3)
            if i:v=v*[1,-1,-1]
            yield v,f
        assert not fp.read()

