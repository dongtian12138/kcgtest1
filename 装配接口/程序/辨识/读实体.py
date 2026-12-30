"""Locate STEP solids with a rigid transform and obtain minimum boundary distance."""
from pathlib import Path
import cadquery as cq,numpy as np
from OCP.BRepExtrema import BRepExtrema_DistShapeShape
from OCP.gp import gp_Trsf
from OCP.TopLoc import TopLoc_Location
import os,json,sys
def step(p):return cq.importers.importStep(str(p)).val()
def position(a,T):
    W=gp_Trsf();W.SetValues(*np.array(T)[:3].ravel().tolist())
    return a.wrapped.Moved(TopLoc_Location(W))
def main(root):
    b=json.loads((root/'input.json').read_text());s=step(b['ring']);q={}
    for k in ('p0058','p0059','p0062'):q[k]=step(root/(k+'.step'))
    for row in b['poses']:
        results={}
        for k,T in row.pop('transforms').items():
            x=BRepExtrema_DistShapeShape()
            x.SetMultiThread(False);x.SetDeflection(1.e-7)
            x.LoadS1(position(q[k],T));x.LoadS2(s.wrapped)
            x.Perform()
            assert x.IsDone()and x.NbSolution()>0
            dist=x.Value()
            a=x.PointOnShape1(1);z=x.PointOnShape2(1)
            assert abs(a.Distance(z)-dist)<1.e-6
            results[k]=dict(distance_mm=dist,hand=list(a.Coord()),connector=list(z.Coord()))
        row['distances']=results;row['minimum_mm']=min(u['distance_mm']for u in results.values())
        print(row['kit'],row['label'],row['step'],round(row['resultant_N'],5),[round(e['distance_mm'],7)for e in results.values()],flush=True)
    (root/'output.json').write_text(json.dumps(b['poses']))
if __name__=='__main__':main(Path(sys.argv[1]))
