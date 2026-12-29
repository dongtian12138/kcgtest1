"""Separate exterior meshes for moving views. Never used for contact computation."""
from pathlib import Path
import numpy as np,cadquery as cq,json,os,hashlib,gc
from OCP.BRepMesh import BRepMesh_IncrementalMesh
root=Path(__file__).resolve().parents[2]
dst=root/'构建/回放/运动网格';dst.mkdir(exist_ok=True,parents=True)
out={}
for prefix in ['J599-R2','TE-D38999-J35-M3']:
 m=root.parent/prefix/'模型';items=json.loads((m/'parts.json').read_text())
 if prefix=='J599-R2':items+=json.loads((m/'备选/插针.json').read_text())
 N=0
 for row in items:
    k=row['name'];n=k[4:]
    if n in ('collet','bond','sleeve','leaf','hood','keeper','blades','moving','wave','insert','seal_support','seal_support_full'):continue
    f=m/row['file']
    key=hashlib.sha256(f.read_bytes()).hexdigest();path=dst/(key+'.npz')
    if not path.is_file():
        obj=cq.importers.importStep(str(f)).val()
        # Absolute chord and angular tolerance. Separate trajectories and
        # exact CAD/closure tests retain their own high-resolution geometry.
        tol,a=(.022,.50)if len(row['xyz'])>1 else ((.041,.25)if n=='coupling_ring'else(.053,.43))
        BRepMesh_IncrementalMesh(obj.wrapped,tol,False,a,False)
        v,t=obj.tessellate(.5,angularTolerance=.6)
        v=np.array([p.toTuple()for p in v]);t=np.asarray(t,dtype=np.int32)
        assert np.isfinite(v).all()and len(t)>3
        np.savez_compressed(path,v=v,f=t,tolerance=tol,angular=a)
        del v,t,obj;gc.collect()
    a=np.load(path,allow_pickle=False);N+=len(a['f'])*len(row['xyz'])
    out[prefix+'_'+k]=dict(digest=key,n=int(len(a['f'])),instances=len(row['xyz']),sag_mm=float(a['tolerance']),angle=float(a['angular']))
    print(prefix,k,len(a['f']),len(row['xyz']),flush=True)
 print(prefix,N,flush=True)
(dst/'index.json').write_text(json.dumps(out,indent=2))
