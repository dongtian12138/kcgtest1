"""Read published STEP geometry instead of assuming that JSON dimensions reached the exported part."""
import cadquery as cq
import numpy as np,json,hashlib,sys
from pathlib import Path
W=Path(__file__).resolve().parents[2]
J=W.parent/'连接器模型发布/分支/J599-R1/模型/CAD'
T=W/'临时/模型核验'
records={}
names=['components/P26_pawls','components/P26_followers','components/P26_crown_1','components/P26_crown_2','Tooth_external','Tooth_internal','J599_20FJ35SN','J599_26FJ35PN']
for name in names:
    src=J/(name+'.step')
    solids=cq.importers.importStep(str(src)).solids().vals()
    box=np.array([[s.BoundingBox().xmin,s.BoundingBox().ymin,s.BoundingBox().zmin,s.BoundingBox().xmax,s.BoundingBox().ymax,s.BoundingBox().zmax]for s in solids])
    lo,hi=box[:,:3].min(0),box[:,3:].max(0); size=hi-lo
    row=dict(sha=hashlib.sha256(src.read_bytes()).hexdigest(),solids=len(solids),valid=all(s.isValid()for s in solids),
             box_mm=size.tolist(),lo=lo.tolist(),hi=hi.tolist())
    if name.startswith('components/'):
        if name.endswith('pawls'):
            row['diameters']=np.round(box[:,3:]-box[:,:3],6).tolist()
        if 'crown' in name:
            verts=np.array([v.toTuple() for s in solids for v in s.Vertices()])
            rr=np.hypot(verts[:,0],verts[:,1])
            teeth=verts[np.abs(rr-19.43)<1e-5]
            phi=np.unique(np.round(np.degrees(np.arctan2(teeth[:,1],teeth[:,0]))%360,6))%360.
            phi=np.unique(phi)
            row.update(teeth=len(phi),phase_deg=float(np.min(phi)),step_deg=float(np.median(np.diff(phi))))
    if name.startswith('Tooth'):
        points=[]
        for s in solids:
            for face in s.Faces():
                a,b,c,d=face._uvBounds();geom=face._geomAdaptor()
                for u in np.linspace(a,b,41):
                    for v in np.linspace(c,d,43):
                        points.append(geom.Value(u,v).Coord())
        np.save(T/(name+'.npy'),points)
    print(name,len(solids),row['valid'],np.round(size,5),row.get('teeth',''),row.get('phase_deg',''),flush=True)
    records[name]=row
    (W/'模型核验/数据/实体回读.json').write_text(json.dumps(records,ensure_ascii=False,indent=2)+'\n')
