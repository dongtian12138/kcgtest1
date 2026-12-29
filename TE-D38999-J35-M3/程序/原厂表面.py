"""Measure datum planes, shell and nut faces in the supplied, unmodified TE reference STEP.
Raw solid is not redistributed by this generator.
"""
from pathlib import Path
from collections import Counter
import hashlib,json,sys,csv,math
import cadquery as cq,numpy as np
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.BRepIntCurveSurface import BRepIntCurveSurface_Inter
from OCP.gp import gp_Lin,gp_Pnt,gp_Dir
root=Path(__file__).resolve().parent.parent
out=root/'验证/来源'
f=Path(sys.argv[1])
h=hashlib.sha256(f.read_bytes()).hexdigest()
assert h=='27a8125236894d01d48ac12f8f777a0951f1926c5ed62a210d05f092d575301c'
shape=cq.importers.importStep(str(f)).val()
assert shape.isValid() and len(shape.Solids())==1
def cut(t,z):
 a=t*math.pi/180.
 line=gp_Lin(gp_Pnt(0.,0.,-z),gp_Dir(math.cos(a),math.sin(a),0.))
 inter=BRepIntCurveSurface_Inter()
 inter.Init(shape.wrapped,line,1e-7)
 ra=set()
 while inter.More():
    r=inter.W()
    if r>=14:ra.add(round(r,6))
    inter.Next()
 return sorted(ra)
faces=[];kinds=Counter()
for i,face in enumerate(shape.Faces()):
 b=face.BoundingBox();g=face.geomType()
 a=BRepAdaptor_Surface(face.wrapped)
 q=dict(i=i,surface=g,area=face.Area(),s0=-b.zmax,s1=-b.zmin,x0=b.xmin,x1=b.xmax,y0=b.ymin,y1=b.ymax,r=None,nx=None,ny=None,nz=None,ax=None,ay=None)
 if g=='CYLINDER':
    c=a.Cylinder()
    d=c.Axis().Direction();p=c.Location()
    q.update(r=c.Radius(),nx=d.X(),ny=d.Y(),nz=d.Z(),ax=p.X(),ay=p.Y())
 if g=='PLANE':
    n=face.normalAt();q.update(nx=n.x,ny=n.y,nz=n.z)
 kinds[g]+=1
 faces.append({k:round(v,7)if isinstance(v,float)else v for k,v in q.items()})
with (out/'原厂插头面.csv').open('w')as fp:
 w=csv.DictWriter(fp,fieldnames=faces[0].keys());w.writeheader();w.writerows(faces)
key=sorted([q for q in faces if q['area']>24 and abs(q['nx']or 0)>.70],key=lambda q:-q['area'])
print('faces',kinds,'planes',len(key),flush=True)
samples=[]
for s in [.1,1.6,2.,3.8,4.,5.5,6.11,6.5,7.,7.8,8.45,9.14,10.3,11.3,12.57,13.44,14.05,14.64,15.05,15.7,16.2,17.35,18.12,19.5,20.2,20.91,21.21,21.75,22.25,23.5,24.2,25.,26.,27.,28.,29.,30.,30.86]:
 for deg in (0.,4.,9.,17.,30.,44.,75.,89.,120.):
    values=cut(deg,s)
    samples.append(dict(s_mm=s,angle_deg=deg,radii_mm=values))
summary=dict(source='C-YDTS26F25-35PNV001',sha256=h,source_coordinate='s = -z, angle from +x towards +y',faces=kinds,readings=samples)
(out/'原厂插头径向剖切.json').write_text(json.dumps(summary,indent=1))
