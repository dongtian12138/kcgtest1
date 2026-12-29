"""Headless CadQuery builders and STEP re-import. Positive Z points towards plug cable."""
from pathlib import Path
import sys,time,math,os,json
import numpy as np
import cadquery as cq
from OCP.BRepGProp import BRepGProp
from OCP.GProp import GProp_GProps
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'模型'))
from te38999 import data,config,read_axes
from 牙体 import build as tooth_build,rotation
from te38999.helix import pair
S=config['shell'];B=config['contact']
root=data.parent;partpath=data/'CAD/components';partpath.mkdir(exist_ok=True)
datalog=root/'验证/几何/零件'
datalog.mkdir(exist_ok=True)
V=cq.Vector
pi=math.pi

def prof(points,side=1,angle=360):
    return cq.Workplane('XZ').polyline([(float(r),float(z)*side) for r,z in points]).close().revolve(angle,(0,0),(0,1)).val()
def cylinder(r,z0,z1):return cq.Solid.makeCylinder(r,abs(z1-z0),V(0,0,min(z0,z1)))
def annulus(ri,ro,z0,z1):
    return prof([(ri,z0),(ro,z0),(ro,z1),(ri,z1)])
def flange_plate():
    a=S['flange_width']/2;cap=S['flange_chamfer']
    pts=[(a-cap,a),(-a+cap,a),(-a,a-cap),(-a,-a+cap),(-a+cap,-a),(a-cap,-a),(a,-a+cap),(a,a-cap)]
    z=-S['flange_end'];w=S['flange_thickness']
    plate=cq.Workplane('XY',origin=(0,0,z)).polyline(pts).close().extrude(w).val()
    tools=[cylinder(18.9,z-1,z+w+1)]
    pos=sum(S['flange_hole_pitch'])/4
    for i in [-1,1]:
        for j in [-1,1]:
            sl=cq.Workplane('XY',origin=(i*pos,j*pos,z-1)).slot2D(S['flange_slot_total'],S['flange_slot_width'],45*i*j).extrude(w+2).val()
            tools.append(sl)
    return plate.cut(*tools)
def keyed(ri,ro,width,z0,z1,angle):
    # chordal key width, cylindrical outside and tangent sides
    box=cq.Solid.makeBox(ro-ri+.5,width,abs(z1-z0),V(ri,-width/2,min(z0,z1)))
    return rotation(box.intersect(cylinder(ro,min(z0,z1)-.3,max(z0,z1)+.3)),angle)
def major_faces(shape,t):
    tooth=tooth_build(t,.035)
    rep=[rotation(tooth,j*120.) for j in range(3)]
    t0=time.time()
    shape=shape.fuse(*rep,tol=5.e-7)
    print('thread join',round(time.time()-t0,2),shape.isValid(),len(shape.Solids()),flush=True)
    assert len(shape.Solids())==1 and shape.isValid()
    return shape.Solids()[0]
def shapeProps(s):
    c=GProp_GProps()
    BRepGProp.VolumeProperties_s(s.wrapped,c,1.e-7,True,False)
    I=c.MatrixOfInertia()
    return dict(volume_mm3=c.Mass(),com_mm=list(c.CentreOfMass().Coord()),
                inertia_mm5=[[I.Value(i+1,j+1) for j in range(3)] for i in range(3)])
def export(name,s,group='socket',material='aluminum',color='#9aa4aa',count=1,inertia=True,check=True,translations=None):
    tic=time.time()
    assert s.isValid() and len(s.Solids())==count and s.Volume()>0,(name,len(s.Solids()),s.isValid(),s.Volume())
    file=partpath/(name+'.step')
    cq.exporters.export(s,str(file))
    p=shapeProps(s) if inertia else {'volume_mm3':s.Volume()}
    if check:
        t=cq.importers.importStep(str(file)).val()
        assert t.isValid() and len(t.Solids())==count,(name,len(t.Solids()),t.isValid())
        vr=shapeProps(t)['volume_mm3'] if inertia else t.Volume()
        rel=abs(vr/p['volume_mm3']-1)
        if rel>1.e-5:raise ValueError((name,vr,p['volume_mm3'],rel))
    else:rel=None
    box=s.BoundingBox()
    p.update(name=name,material=material,group=group,color=color,n=count,valid=True,volume_read_error=rel,
        bounds_mm=[[float(getattr(box,k+end)) for k in 'xyz'] for end in ['min','max']])
    if translations is not None:
        p.update(translations_mm=np.array(translations).tolist())
    (datalog/(name+'.json')).write_text(json.dumps(p,indent=2))
    print(name,round(p['volume_mm3'],5),count,'read',rel,round(time.time()-tic,2),flush=True)
    return s
def load(name):return cq.importers.importStep(str(partpath/(name+'.step'))).val()
def repeated(part,n,phase=0):
    return cq.Compound.makeCompound([rotation(part,phase+360*i/n) for i in range(n)])

