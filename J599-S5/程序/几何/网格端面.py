"""独立检查接触三角面相对配对 STEP 轮廓的误差。"""
from 通用 import *
import numpy as np,trimesh
from trimesh.ray.ray_pyembree import RayMeshIntersector
def ray(q,r,caster,start,sign):
    aa=np.radians(q)
    pts=np.c_[r*np.cos(aa),r*np.sin(aa),np.full(len(q),start)]
    ray=np.zeros_like(pts);ray[:,2]=sign
    v,ids,t=caster.intersects_location(pts,ray,multiple_hits=False)
    out=np.full(len(q),np.nan)
    out[ids]=v[:,2]
    assert np.isfinite(out).all()
    return out
def check():
    f=data/'表面/J599_contact.npz'
    with np.load(f,allow_pickle=False)as m:
        caster={k:RayMeshIntersector(trimesh.Trimesh(m[k+'_v'],m[k+'_f'],process=False))for k in ('nut','rear_stop')}
    exact=np.genfromtxt(report/'端面配对误差.csv',encoding='utf8',delimiter=',',skip_header=1)
    x=np.arange(-600,601)*.01
    offsets=np.arange(-500,501,2)
    assert np.max(abs(exact[:,0]-offsets*.01))<1.e-8
    rows=[]
    for j in range(4):
        for r in (19.56,20.4,21.24):
            a=ray(x+90*j+L['phase_deg'],r,caster['rear_stop'],19.30,1.)
            b=ray(x+90*j,r,caster['nut'],18.90,-1.)
            assert a.min()>19.49 and a.max()<19.76 and b.min()>18.34 and b.max()<18.71
            g=np.array([np.min(a[:-d]-b[d:])if d>0 else np.min(a[-d:]-b[:d])if d<0 else np.min(a-b)for d in offsets])
            delta=(g-exact[:,1])*1000.
            rows.append(dict(lobe_index=j,r_mm=r,minimum_gap_mm=g.min(),maximum_gap_mm=g.max(),min_delta_um=delta.min(),
                max_delta_um=delta.max(),p95_abs_um=np.percentile(abs(delta),95),n=len(delta)))
    savecsv(report/'接触面与STEP差值.csv',rows)
    print('mesh paired errors',min(q['min_delta_um']for q in rows),max(q['max_delta_um']for q in rows))
if __name__=='__main__':check()
