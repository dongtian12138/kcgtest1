"""Read-only partial measurements. Do not count these as completed trials."""
from 起点 import *
import numpy as np, csv
def view(d,name,n,dt):
    p=d/name
    count=p.stat().st_size//(n*np.dtype(dt).itemsize)
    if count==0:return np.empty((0,n),dtype=dt)
    return np.memmap(p,dtype=dt,mode='r',shape=(count,n))
for d in sorted((T/'预验').iterdir()):
    if not (d/'digits.f32').exists() or (d/'status.json').exists() and '--all' not in sys.argv:continue
    z=view(d,'steps.f64',18,'d')
    f=view(d,'digits.f32',24,'f')
    if len(z)==0 or len(f)==0:continue
    a=np.linalg.norm(f[:,15:].reshape(-1,3,3)[:,::-1],axis=-1)
    hz=7680*(int(d.name[2]) if d.name.startswith('加密') else 1)
    print(d.name,round(len(f)/hz,2),'s',np.round(a.max(0),2),'over',round((a.max(1)>30).sum()/hz,3),'touch',((a[:-1]==0)&(a[1:]>30)).sum(),'seat',round(z[:,10].max(),1),'z',round(z[-1,16],4))
