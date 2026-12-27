"""Read-only section gauge for the two archived surface representations."""
import numpy as np
from pathlib import Path
from collections import Counter
import csv, json
root=Path(__file__).resolve().parents[1]
old=np.load(root.parent/'J35配合优化/依据/real.npz')
def disk():
    with (root.parent/'J35螺纹修复与盲测/方法/finish/socket.bin').open('rb') as f:
        for k in ['A','B']:
            nv,nf=np.fromfile(f,'<i4',2)
            v=np.fromfile(f,'<f8',3*nv).reshape(-1,3);t=np.fromfile(f,'<i4',3*nf).reshape(-1,3)
            yield k,(v,t)
def rings(v,t,z):
    points=[]
    edges=t[:,[[0,1],[1,2],[2,0]]].reshape(-1,2)
    p=v[edges[:,0]];q=v[edges[:,1]]
    passed=(p[:,2]<=z)&(q[:,2]>z)
    p=p[passed];q=q[passed]
    return p+(q-p)*((z-p[:,2])/(q[:,2]-p[:,2]))[:,None]
def sections():
    data={k:(old[k+'v'],old[k+'f']) for k in ['nut','socket','core']};data.update(dict(disk()))
    for key,(v,t) in data.items():
        r=np.linalg.norm(v[:,:2],axis=1)
        print(key,v.shape,t.shape,v[:,2].min().round(5),v[:,2].max().round(5),r.min().round(5),r.max().round(5))
        if key not in ('A','B'):
            print('r,z', Counter(list(map(tuple,np.round(np.column_stack([r,v[:,2]])[r>16],4)))).most_common(12))
        for z in [-.1,-.5,-1.65,-2.1,-2.4,-3.,-3.5,-4,-5,-5.5,-6.25,-6.6,-6.8,-7.5,-8,-9.75,-10.5,-11.5,-12.7,-13.5,-14.7,-15.5,-16.6,-18,-20,-21.5]:
            q=rings(v,t,z+1.e-6);r=np.linalg.norm(q[:,:2],axis=1);r=r[r>16.]
            if key in ('nut','socket'): continue
            if not len(r):continue
            print(z,len(r),np.quantile(r,[0,.5,1]).round(4),Counter(np.round(r,3)).most_common(2))
if __name__=='__main__':sections()
