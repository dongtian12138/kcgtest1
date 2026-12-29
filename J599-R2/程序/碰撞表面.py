"""Triangle shells from the exact components, retaining concavity and flange apertures."""
from j599.grip import *
from j599 import data
from j599.facets import slice_tooth,read_pair,write_pair
from j599.helix import pair
import json,trimesh
from pathlib import Path
root=data.parent;out=data/'表面';out.mkdir(exist_ok=True)
def export():
    index={'nut':'P26_coupling_ring','core':'P26_housing','fixed':'P26_fixed','band':'P26_shield','socket':'S20_housing','flange':'flange_plate','body_rear':'P26_grommet'}
    a={};report={}
    for k,name in index.items():
        inp=np.load(root/'构建/mesh'/(name+'.npz'),allow_pickle=False)
        m=trimesh.Trimesh(inp['v'],inp['f'],process=True)
        assert m.is_watertight and m.is_winding_consistent and m.volume>0
        v=np.ascontiguousarray(m.vertices,dtype='<f4');f=np.ascontiguousarray(m.faces,dtype='<i4')
        a[k+'_v']=v;a[k+'_f']=f
        report[k]=dict(source=name,triangles=len(f),vertices=len(v),oriented=True,closed=True,volume_mm3=m.volume,bounds_mm=m.bounds.tolist())
    np.savez_compressed(out/'J599_contact.npz',**a)
    (root/'验证/几何/闭合表面.json').write_text(json.dumps(report,indent=2))
    return a
def check(a):
    v=a['nut_v'];f=a['nut_f']
    m=trimesh.Trimesh(v,f,process=False)
    from trimesh.ray.ray_pyembree import RayMeshIntersector
    cast=RayMeshIntersector(m)
    rows=[]
    for z in (4.,6.8,8.5,11.5,14.,15.75,16.5,18.,21.6):
        ph=(np.arange(7200)+.371)*np.pi/3600.
        u=np.c_[np.cos(ph),np.sin(ph),np.zeros_like(ph)]
        start=u*26.+[0,0,z]
        hit,j,face=cast.intersects_location(start,-u,multiple_hits=False)
        assert len(j)==len(ph)
        q=np.zeros(len(ph));q[j]=np.linalg.norm(hit[:,:2],axis=1)
        R,t=shape(ph,z)
        err=np.abs(R-q)
        row={'station_mm':z,'n':len(q),'min_mm':float(q.min()),'max_mm':float(q.max()),'errors_um_median_p95_p99_max':np.round(1000*np.percentile(err,[50,95,99,100]),4).tolist(),
            'more_than_20um':int((err>.020).sum()),'grooves_hit':int(((t==2)&(np.roll(t,1)!=2)).sum()),'slots_hit':int(((t==3)&(np.roll(t,1)!=3)).sum())}
        print(row,flush=True);rows.append(row)
    (root/'验证/几何/抓握截面.json').write_text(json.dumps(rows,indent=2))
def m2surfaces():
    for step in (1.,.5,.25):
        f=out/('threads_%.2f.bin'%step)
        shapes=[slice_tooth(x,step) for x in pair()]
        if f.is_file():
            for (u,t),(a,b)in zip(read_pair(f),shapes):
                assert np.max(abs(a-u))<1.e-8 and np.array_equal(b,t)
        else:write_pair(f,shapes)
        if step==.5:
            for n,(v,t) in zip(['BB_external','DD_internal'],shapes):
                path=out/(n+'.stl')
                if not path.is_file():trimesh.Trimesh(v,t,process=False).export(path)
if __name__=='__main__':
    import sys
    if len(sys.argv)==1 or 'grip'in sys.argv:check(export())
    if len(sys.argv)==1 or 'threads'in sys.argv:m2surfaces()
