"""Reopen the BREP objects exported from a fresh FreeCAD session at the
same integration precision as the STEP check. Run after 生成FreeCAD.FCMacro."""
from pathlib import Path
import argparse,json,hashlib
import cadquery as cq
from OCP.BRepGProp import BRepGProp
from OCP.GProp import GProp_GProps
def sha(p):
 with p.open('rb')as h:return hashlib.file_digest(h,'sha256').hexdigest()
def volume(s):
    g=GProp_GProps();BRepGProp.VolumeProperties_s(s.wrapped,g,1e-7,True,False)
    return float(g.Mass())
def check(d,k,dest):
    p=d/'回读';rows=json.loads((p/(k+'.json')).read_text());assert rows['sha256']==sha(d/rows['asset'])
    total=ref=0.;n=0
    for a in rows['parts']:
        name=a['name'];b=p/(k+'_'+name+'.brep')
        shape=cq.Shape.importBrep(str(b))
        assert len(shape.Solids())==a['n'] and shape.isValid()and a['valid']
        v=sum(volume(z)for z in shape.Solids());q=a['expected_mm3'];n+=len(shape.Solids())
        a.update(brep_sha256=sha(b),aligned_volume_mm3=v,relative_difference=v/q-1);total+=v;ref+=q
        if name=='P26_rear_collar':assert a['group']=='ring'
    assert n==rows['solids']
    err=total/ref-1
    rows.update(total_mm3=total,from_manifest_mm3=ref,volume_relative_error=err,all_solid_count=n,volume_precision=1e-7)
    print(k,n,err,max(abs(row['relative_difference'])for row in rows['parts']),flush=True)
    dest.mkdir(exist_ok=True,parents=True);(dest/(k+'_FreeCAD.json')).write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n')
    assert abs(err)<1.e-6
if __name__=='__main__':
    if not __debug__:raise RuntimeError('requires assertions')
    a=argparse.ArgumentParser();a.add_argument('input',type=Path);a.add_argument('--dest',type=Path,required=True)
    u=a.parse_args()
    for k in 'ABC':check(u.input,k,u.dest)
