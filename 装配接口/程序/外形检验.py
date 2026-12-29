from pathlib import Path
import json,sys,numpy as np
base=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(base),str(base.parent/'TE-D38999-J35-M3/模型'),str(base.parent/'J599-R2/模型')]
import 抓持 as mesh
from te38999 import grip as te
from j599 import grip as j
def test(name,mod,f,z,n=2160):
    V=f(mod.S)
    ang=(np.arange(n)+.371)*np.pi*2/n
    empirical=mesh.intersection(V,ang,np.asarray(z))
    ideal=mod.shape(ang[None],np.asarray(z)[:,None])[0]
    err=empirical-ideal
    raw=[]
    for station,e in zip(z,err):
        rec=dict(z=station,median_mm=float(np.median(abs(e))),P99_mm=float(np.percentile(abs(e),99)),
              worst_in_mm=float(-min(e)),worst_out_mm=float(max(e)),count_outside_002mm=int((abs(e)>.02).sum()),
              angle_deg=float(np.rad2deg(ang[abs(e).argmax()])))
        print(name,station,*np.round([rec[k]for k in ['P99_mm','worst_in_mm','worst_out_mm','count_outside_002mm','angle_deg']],4),flush=True)
        raw.append(rec)
    import igl
    # A radial ray has a discontinuity at the lip of a milled pocket.
    # Report the physical distance to the CAD surface in addition to the raw ray jumps.
    v,f=mod.read_surface('nut')
    points=np.stack([empirical*np.cos(ang[None,:]),empirical*np.sin(ang[None,:]),empirical*0+np.asarray(z)[:,None]],axis=-1)
    sq,ix,near=igl.point_mesh_squared_distance(np.ascontiguousarray(points.reshape(-1,3)),
        np.ascontiguousarray(v,dtype=float),np.ascontiguousarray(f,dtype=np.int64))
    nearest=np.sqrt(sq).reshape(empirical.shape)
    for r,val in zip(raw,nearest):
        r['CAD_closest_mm_Q99_max']=np.percentile(val,[99.,100.]).tolist()
    info=dict(cells=len(V),n=n,stations=len(z),total_samples=int(nearest.size),CAD_minimum_distance_mm_percentiles_50_95_99_100=np.percentile(nearest,[50,95,99,100]).tolist(),
        radial_jump_above_002mm=int((abs(err)>.02).sum()),largest_radial_jump_mm=float(abs(err).max()),profiles=raw)
    print('nearest',name,info['total_samples'],np.percentile(nearest,[50,95,99,100]),flush=True)
    (base/'验证'/(name+'指面.json')).write_text(json.dumps(info,indent=2))
if __name__=='__main__':
    test('TE',te,mesh.te,[1.56,2.,5.79,6.10,6.15,6.23,6.32,7.0,8.8,11.6,20.1,20.79,21.28])
    test('J599',j,mesh.j599,[1.56,2.,5.89,6.10,6.48,7.05,7.23,7.5,8.6,12.,13.22,14.1,15.06,15.8,16.1,16.25,16.33,16.82,18.,22.21])
