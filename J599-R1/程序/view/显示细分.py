"""Tessellate the actual imported parts. CAD and contact meshes are never modified."""
import sys,os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from 几何库 import *
from OCP.BRepMesh import BRepMesh_IncrementalMesh
folder=root/'构建/mesh'
for d in json.loads((data/'parts.json').read_text()):
    n=d['name']
    if n in ['P26_housing','P26_coupling_ring','S20_housing']:
        a=cq.importers.importStep(str(data/d['file'])).val()
        BRepMesh_IncrementalMesh(a.wrapped,.014,False,.14,False)
        v,f=a.tessellate(.5)
    elif len(d['xyz'])>1 or n.endswith(('_insert','_grommet','_seal_support','_face','_pawls')):
        a=cq.importers.importStep(str(data/d['file'])).val()
        v,f=a.tessellate(.044,.56 if len(d['xyz'])>1 else .32)
        n='lite_'+n
    else:continue
    v=np.array([q.toTuple() for q in v],dtype='<f4');f=np.array(f,dtype='<i4')
    np.savez_compressed(folder/(n+'.npz'),v=v,f=f)
    print(n,len(v),len(f),flush=True)

