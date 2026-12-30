"""Port the same KCG pad into an isolated contact model. Complete the
intersection of two simultaneous clipping planes with a reference triangle.
No extra contact body, actuator, spring or fit to force data is involved.
"""
from pathlib import Path
from 零件核查 import read,sha,raster
from scipy.spatial import ConvexHull
import numpy as np,mujoco as mj,xml.etree.ElementTree as ET,argparse,json,shutil,tempfile
def edges(face,first):
    # Keep all original vertices. Supplement only actual material from the
    # CAD tessellation at intersections with the two cutting planes.
    lines=face[(face[:,:,1].min(1)<=first)&(face[:,:,1].max(1)>=first)]
    return lines
def corners(tri,first,lo,hi):
    a=tri[:,0];b=tri[:,1]-a;c=tri[:,2]-a
    det=b[:,1]*c[:,2]-b[:,2]*c[:,1];det[abs(det)<1.e-14]=np.nan
    pts=[]
    for k in (lo,hi):
        y=first-a[:,1];z=k-a[:,2]
        u=(y*c[:,2]-z*c[:,1])/det;v=(z*b[:,1]-y*b[:,2])/det
        mask=(u>=-1.e-10)&(v>=-1.e-10)&(u+v<=1.+1.e-10)
        pts.extend(a[mask]+b[mask]*u[mask,None]+c[mask]*v[mask,None])
    return np.asarray(pts).reshape(-1,3)
def create(src,target,kit):
    src=src.resolve(strict=True);target=target.resolve()
    assert not target.exists()and not target.is_relative_to(src)
    if shutil.disk_usage(target.parent).free<309*2**30:raise RuntimeError('reserve')
    meta=read(src/'model_provenance.json');assert meta['source_nq']==30 and 'kit_bridge'in meta and 'rib_intersection'not in meta
    with np.load(kit/'审查/指垫原面.npz',allow_pickle=False)as raw:
        verts=raw['v'];tri=raw['t'];source=str(raw['source'])
    with np.load(src/'data/surfaces.npz',allow_pickle=False)as img:
        refs={k:img[k]for k in img.files if k.startswith('finger_f')and any(s in k for s in ('f1Link3','f2Link2','f3Link3'))}
    t=verts[tri];clip=edges(t,52.)
    ext=[np.vstack([corners(clip,52.,z-.24,z+.24) for z in range(-8,9,2)])]
    for z in range(-9,10,2):
        lo=-10.01 if z==-9 else z-.75;hi=10.01 if z==9 else z+.75
        ext.append(corners(clip,52.,lo,hi))
    doc=ET.parse(src/'data/grasp.xml');idx=read(src/'data/kit.json')
    changes={}
    for i,key in enumerate(('f1Link3','f2Link2','f3Link3'),1):
        V=refs['finger_'+key+'_v'];f=refs['finger_'+key+'_f']
        X=verts[tri].reshape(-1,3);Y=V[f[-len(tri):]].reshape(-1,3)
        a,b=X.mean(0),Y.mean(0);u,_,vt=np.linalg.svd((X-a).T@(Y-b))
        rot=u@vt;shift=b-a@rot
        assert np.linalg.det(rot)>.999999 and np.linalg.norm(X@rot+shift-Y,axis=1).max()<1.e-7
        for j,x in enumerate(ext,2):
            name=f'f{i}_f{4-i}_tip_pad_{j}';m=doc.find('.//mesh[@name="'+name+'"]')
            v=np.fromstring(m.get('vertex'),sep=' ').reshape(-1,3)
            assert len(v)==idx['shapes'][name]['n']
            P=x@rot+shift;old=ConvexHull(v)
            loss=np.max(P@old.equations[:,:3].T+old.equations[:,3],axis=1)
            P=P[loss>1.e-7]
            if not len(P):continue
            U=np.vstack([v,P]);h=ConvexHull(U)
            # Preserve every old sample point inside the new convex solid.
            assert h.volume+1.e-10>=old.volume
            v1=U[h.vertices];m.set('vertex',' '.join(format(z,'.15g')for z in v1.ravel()))
            idx['shapes'][name]['n']=len(v1)
            changes[name]=dict(before=len(v),added_clipping_points=len(P),after=len(v1),
                  delta_mm3=float(h.volume-old.volume),max_preexisting_face_violation_mm=float(max(loss)))
    with tempfile.TemporaryDirectory(dir=target.parent)as work:
        d=Path(work)/'model'
        shutil.copytree(src,d,ignore=shutil.ignore_patterns('bin','*.so','*.pyc','__pycache__','*.log'))
        (d/'bin').mkdir();doc.write(d/'data/grasp.xml',encoding='utf8',xml_declaration=False)
        (d/'data/kit.json').write_text(json.dumps(idx,ensure_ascii=False,indent=1)+'\n')
        m,n=[mj.MjModel.from_xml_path(str(a/'data/grasp.xml'))for a in (src,d)]
        for k in ('body_mass','body_inertia','body_pos','geom_friction','geom_contype','geom_conaffinity','geom_solimp','geom_solref','actuator_gainprm','actuator_biasprm','eq_data','dof_armature','dof_damping'):
            assert np.array_equal(getattr(m,k),getattr(n,k)),k
        assert m.ngeom==n.ngeom and m.nmesh==n.nmesh and len(changes)>0
        for i in range(m.ngeom):
            if m.geom(i).name in changes:continue
            for field in ('pos','quat','size'):
                assert np.array_equal(getattr(m.geom(i),field),getattr(n.geom(i),field))
        for name in ('data/grasp.xml','data/kit.json'):
            meta['diff'].setdefault(name,dict(source=sha(src/name)))['output']=sha(d/name)
        meta['rib_intersection']=dict(source=sha(src/'model_provenance.json'),program=sha(Path(__file__)),pad_step=source,changed=changes)
        (d/'model_provenance.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
        d.rename(target)
    print(meta['target'],len(changes),'geometries, total added volume',sum(x['delta_mm3']for x in changes.values()))
if __name__=='__main__':
    if not __debug__:raise SystemExit('Run without -O')
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('kit',type=Path)
    p.add_argument('original',type=Path);p.add_argument('output',type=Path)
    u=p.parse_args();create(u.original,u.output,u.kit)
