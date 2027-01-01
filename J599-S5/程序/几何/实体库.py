"""可复算的实体构造、积分与 STEP 回读。长度为 mm。"""
from 通用 import *
import math, numpy as np, cadquery as cq
from math import pi,cos,sin,radians,degrees,atan2,sqrt
from OCP.BRepGProp import BRepGProp
from OCP.GProp import GProp_GProps
from 螺旋面 import build as tooth_build,rotation
from j599.helix import pair
V=cq.Vector
def prof(points,angle=360):
    return cq.Workplane('XZ').polyline(points).close().revolve(angle,(0,0),(0,1)).val()
def cyl(r,z0,z1):
    return cq.Solid.makeCylinder(r,z1-z0,V(0,0,z0))
def ann(ri,ro,z0,z1,start=0,end=360):
    assert ri<ro and z0<z1 and start<end
    return rotation(prof([(ri,z0),(ro,z0),(ro,z1),(ri,z1)],end-start),start)
def keyed(ri,ro,width,z0,z1,angle):
    box=cq.Solid.makeBox(ro-ri+.5,width,z1-z0,V(ri,-width/2,z0))
    return rotation(box.intersect(cyl(ro,z0-.3,z1+.3)),angle)
def axial(s,delta):
    return s.translate((0,0,delta))
def props(s):
    c=GProp_GProps()
    BRepGProp.VolumeProperties_s(s.wrapped,c,1.e-7,True,False)
    I=c.MatrixOfInertia()
    return dict(volume_mm3=c.Mass(),com_mm=list(c.CentreOfMass().Coord()),
                inertia_mm5=[[I.Value(i+1,j+1) for j in range(3)] for i in range(3)])
def vol(s):
    return sum(abs(props(i)['volume_mm3'])for i in s.Solids())
def common(a,b):
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Common
    from OCP.TopTools import TopTools_ListOfShape
    q=TopTools_ListOfShape()
    q.Append(a.wrapped)
    w=TopTools_ListOfShape()
    w.Append(b.wrapped)
    op=BRepAlgoAPI_Common()
    op.SetArguments(q)
    op.SetTools(w)
    op.SetRunParallel(False)
    op.SetFuzzyValue(1.e-7)
    op.Build()
    if not op.IsDone() or op.Shape().IsNull():
        raise ArithmeticError('实体求交失败')
    return vol(cq.Shape.cast(op.Shape()))
def loadp(path):
    parts=cq.importers.importStep(str(path)).vals()
    return parts[0] if len(parts)==1 else cq.Compound.makeCompound(parts)
def load(name):
    return loadp((cad if name.endswith('one_piece') else components)/(name+'.step'))
def checked(s,n=1):
    assert s.isValid() and len(s.Solids())==n and s.Volume()>0,(s.isValid(),len(s.Solids()),s.Volume())
    return s
def export(name,s,group,material,color,count=1):
    checked(s,count)
    file=components/(name+'.step')
    cq.exporters.export(s,str(file))
    t=checked(loadp(file),count)
    q=props(t)
    err=abs(q['volume_mm3']/props(s)['volume_mm3']-1)
    assert err<1e-6,(name,err)
    box=t.BoundingBox()
    q.update(name=name,material=material,group=group,color=color,n=count,valid=True,volume_read_error=err,
        bounds_mm=[[float(getattr(box,k+end)) for k in 'xyz'] for end in ['min','max']])
    dump(details/(name+'.json'),q)
    print(name,round(q['volume_mm3'],8),'mm³',count,'read',err,flush=True)
    return t
