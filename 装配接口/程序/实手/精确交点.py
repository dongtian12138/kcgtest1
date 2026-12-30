"""Read-only STEP cylinder/plane/rib surface intersection check."""
from pathlib import Path
from OCP.gp import gp_Lin,gp_Pnt,gp_Dir
from OCP.IntCurvesFace import IntCurvesFace_ShapeIntersector
import sys,json,cadquery as cq
model,request,out=map(Path,sys.argv[1:])
obj=cq.importers.importStep(str(model)).val()
assert obj.isValid()and len(obj.Solids())==1
q=IntCurvesFace_ShapeIntersector()
q.Load(obj.wrapped,1.e-8)
answer=[]
for y,z in json.loads(request.read_text()):
    q.Perform(gp_Lin(gp_Pnt(-30.,y,z),gp_Dir(1.,0.,0.)),0.,40.)
    assert q.IsDone()and q.NbPnt()>=2,(y,z,q.NbPnt())
    answer.append(min(q.Pnt(i).X()for i in range(1,q.NbPnt()+1)))
out.write_text(json.dumps(answer,allow_nan=False))
