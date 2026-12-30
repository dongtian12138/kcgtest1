"""Align the optional flexible harness model to the actual lever arm.
Calibrate the existing axial-only depth fit from the rear dielectric face.
No angular key information, sensing rate, controller or score is added.
"""
from pathlib import Path
import argparse,os,sys,re,hashlib,json,shutil,tempfile,subprocess as sp
import numpy as np
base=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(base))
from 接口几何 import Model,meshes,read,sha
def points(meta):
    z=Model.from_build(meta)
    v,f=next((v,f)for k,v,f in meshes(z.glb)if k=='P26_grommet')
    face=round(float(v[:,2].max()),5)
    t=v[f];c=t.mean(1);rad=np.linalg.norm(c[:,:2],axis=1)
    mask=(rad>=9.2)&(rad<=14.8)&(np.abs(t[:,:,2]-face).max(1)<1.e-4)
    area=.5*np.abs(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0])[:,2])
    projected=float(area[mask].sum())
    assert mask.sum()>10 and projected>100
    length=z.S['plug_length']
    assert length>=face
    return length,face,projected,sha(z.glb)
def front_radius(model):
    # Directionless radial mean of the actual triangle fan seen by the depth
    # sensor. No angular location of any key is passed to the estimator.
    with np.load(model/'data/surfaces.npz',allow_pickle=False)as data:
        v=data['socket_v'].astype(float)
    plane=v[abs(v[:,2])<1.e-5,:2];r=np.linalg.norm(plane,axis=1)
    ring=np.unique(plane[r>r.max()-1.e-4],axis=0)
    order=np.argsort(np.arctan2(ring[:,1],ring[:,0]));x=ring[order];y=np.roll(x,-1,axis=0)
    a=np.unwrap(np.arctan2(x[:,1],x[:,0]));gap=np.diff(np.r_[a,a[0]+np.pi*2])
    assert min(gap)>0 and max(gap)<.1
    def solve(n):
        nodes,weights=np.polynomial.legendre.leggauss(n)
        phi=a[:,None]+.5*gap[:,None]*(1.+nodes[None,:]);w=y-x
        ray=(x[:,0]*y[:,1]-x[:,1]*y[:,0])[:,None]/(np.cos(phi)*w[:,1,None]-np.sin(phi)*w[:,0,None])
        return float(gap@(ray@weights)/(4*np.pi))
    ref=solve(16);assert abs(solve(8)-ref)<1.e-11
    return dict(facets=len(x),vertex_radius_mm=float(r.max()),mean_mm=ref,mean_8pt_mm=solve(8),
                previous_mm=19.571*(1.-(np.pi/70.)**2/3.))
def transform(source,output):
    src=source.resolve(strict=True);dest=output.resolve()
    if dest.exists() or dest.is_relative_to(src):raise FileExistsError(dest)
    if shutil.disk_usage(dest.parent).free<308*2**30:raise RuntimeError('protect reserve')
    doc=read(src/'model_provenance.json')
    assert 'kit_bridge'in doc and 'rib_intersection'in doc and 'mount_geometry'not in doc
    L,Z,A,G=points(doc);assert G==doc['glb_sha256']
    rim=front_radius(src)
    with tempfile.TemporaryDirectory(dir=dest.parent)as tmp:
        d=Path(tmp)/'model'
        shutil.copytree(src,d,ignore=shutil.ignore_patterns('bin','*.pyc','*.log','*.so','__pycache__'))
        (d/'bin').mkdir()
        old='31.0134';contact=d/'physics/contact.hpp'
        assert contact.read_text().count('0., 0., '+str(L)+'}')==1
        changes={'physics/rod.hpp':('tip_z=.0310134;',f'tip_z={L:.6f}e-3;',1),
                 'twin/inhand.py':(old,str(Z),3)}
        for name,(original,repl,n) in changes.items():
            p=d/name;s=p.read_text();assert s.count(original)==n
            s=s.replace(original,repl)
            if name=='twin/inhand.py':
                pattern='radius=19.571*(1.-(np.pi/70.)**2/3.)'
                assert s.count(pattern)==1
                s=s.replace(pattern,'radius='+format(rim['mean_mm'],'.16g'))
                s=s.replace('Radius of the M2 socket nose, correcting the mean sagitta of','Mean radial distance to the projected edges of').replace('the 70 facets. This has no dependence','the current rim. This has no dependence')
            p.write_text(s)
            doc['diff'].setdefault(name,dict(source=sha(src/name)))['output']=sha(p)
        for snapshot in d.rglob('*'):
            key=str(snapshot.relative_to(d))
            if snapshot.is_file() and key not in changes:assert sha(snapshot)==sha(src/key)
        for name,part in doc['diff'].items():
            if part['output']:assert sha(d/name)==part['output']
        doc['mount_geometry']=dict(source=sha(src/'model_provenance.json'),script=sha(Path(__file__)),
             shell_mm=L,lever_mm=L,dynamic_root_mm=L,visual_dielectric_mm=Z,rim=rim,rear_projected_area_mm2=A,
             old_depth_reference_mm=float(old),old_dynamic_root_mm=float(old),visual_change_mm=Z-float(old),
             mechanical_change_mm=L-float(old),changed_files=sorted(changes),unchanged_controller=True)
        (d/'model_provenance.json').write_text(json.dumps(doc,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
        d.rename(dest);print(doc['target'],'rear dielectric plane',Z,'tether and lever',L,flush=True)
if __name__=='__main__':
    if not __debug__:raise SystemExit('checks require Python without -O')
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('target',type=Path);x=p.parse_args()
    transform(x.source,x.target)
