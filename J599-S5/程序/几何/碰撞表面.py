"""取自装配实体的闭合三角面。后圈、止推环、挡圈三者分离。"""
from 通用 import *
from j599.grip import shape
import numpy as np,trimesh
out=data/'表面'
index={'nut':'P26_coupling_ring','core':'P26_housing','rear_collar':'P26_rear_collar',
       'rear_stop':'P26_rear_stop','snap_ring':'P26_snap_ring','band':'P26_shield',
       'socket':'S20_housing','flange':'flange_plate','body_rear':'P26_grommet'}
def export():
    out.mkdir(exist_ok=True)
    a={};summary={}
    parts={p['name']:p for p in family()}
    for k,name in index.items():
        file=meshdir/(name+'.npz')
        inp=np.load(file,allow_pickle=False)
        m=trimesh.Trimesh(inp['v'],inp['f'],process=True)
        assert m.is_watertight and m.is_winding_consistent and m.volume>0,(k,m.is_watertight,m.is_winding_consistent,m.volume)
        v=np.ascontiguousarray(m.vertices,dtype='<f4');f=np.ascontiguousarray(m.faces,dtype='<i4')
        a[k+'_v']=v;a[k+'_f']=f
        p=parts.get(name,{})
        summary[k]=dict(source=name,group=p.get('group','socket'),triangles=len(f),vertices=len(v),
            oriented=True,closed=True,volume_mm3=m.volume,bounds_mm=m.bounds.tolist(),
            relative_to_cad=m.volume/p['volume']-1 if p else None)
        print(k,m.volume,m.is_watertight,len(f))
    file=out/'J599_contact.npz'
    np.savez_compressed(file,**a)
    with np.load(file,allow_pickle=False)as reread:
        assert all(np.array_equal(v,reread[k])for k,v in a.items())
    dump(report/'闭合表面.json',summary)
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
    assert all(r['grooves_hit']==120 and r['slots_hit']==8 for r in rows if r['station_mm'] in (8.5,11.5,14.))
    dump(report/'抓握截面.json',rows)
if __name__=='__main__':check(export())
