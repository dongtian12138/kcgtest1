"""Generate three true finite thread starts by interpolating the six ruled helical patches."""
from pathlib import Path
import math,sys,time
import cadquery as cq
from OCP.Geom import Geom_BSplineSurface
from OCP.TColStd import TColStd_Array1OfInteger,TColStd_Array1OfReal
from scipy.interpolate import make_interp_spline
from OCP.gp import gp_Pnt
from OCP.TColgp import TColgp_Array2OfPnt
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
from OCP.BRepLib import BRepLib
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"模型"))
from te38999.helix import *
from te38999 import data
import json
root=data.parent
def patch(p):
    # Interpolate both directions with quintic not-a-knot splines. Natural
    # cubic end conditions flatten the terminal turn and bias its clearance.
    n,m=p.shape[:2];k=5
    us=make_interp_spline(np.linspace(0,1,n),p,k=k,axis=0)
    vs=make_interp_spline(np.linspace(0,1,m),us.c,k=k,axis=1)
    poles=vs.c.swapaxes(0,1)
    a=TColgp_Array2OfPnt(1,n,1,m)
    for i in range(n):
        for j in range(m):a.SetValue(i+1,j+1,gp_Pnt(*poles[i,j]))
    def entries(ka):
        knots,mul=np.unique(ka,return_counts=True);N=len(knots)
        x=TColStd_Array1OfReal(1,N); y=TColStd_Array1OfInteger(1,N)
        for i in range(N):x.SetValue(i+1,float(knots[i]));y.SetValue(i+1,int(mul[i]))
        return x,y
    u,mu=entries(us.t);v,mv=entries(vs.t)
    surf=Geom_BSplineSurface(a,u,v,mu,mv,k,k,False,False)
    return cq.Face(BRepBuilderAPI_MakeFace(surf,1.e-8).Face())
def build(T,extra=0.,n=(12,22,92)):
    faces=[]
    for i in range(3):
        j,k=(i+1)%3,(i+2)%3
        for b in (0.,1.):
            uvw=[None]*3
            uvw[i]=b
            uvw[j],uvw[k]=np.meshgrid(np.linspace(0,1,n[j]),np.linspace(0,1,n[k]),indexing='ij')
            pts=T.eval(*uvw,extra=extra)
            # determinant of the parameterization is negative
            if b:pts=pts[::-1]
            faces.append(patch(pts))
    shell=cq.Shell.makeShell(faces)
    if not shell.Closed(): raise RuntimeError('thread sewing')
    solid=cq.Solid.makeSolid(shell)
    assert BRepLib.OrientClosedSolid_s(solid.wrapped)
    if not solid.isValid(): raise RuntimeError('invalid tooth')
    return solid
def rotation(s,deg):return s.rotate((0,0,0),(0,0,1),deg)
def check(a,f):
    cq.exporters.export(a,str(f))
    read=cq.importers.importStep(str(f)).solids().vals()
    return dict(solids=len(read),read_volume_mm3=sum(v.Volume(1e-8) for v in read),read_valid=all(v.isValid() for v in read))
def main():
    facts=[]
    for txt,T in zip(['external','internal'],pair()):
        s=build(T)
        t0=time.time();allparts=cq.Compound.makeCompound([rotation(s,i*120) for i in range(3)])
        q=check(allparts,data/'CAD'/('Tooth_'+txt+'.step'))
        v=T.volume()*3
        q.update(side=txt,exact_mm3=v,rel_volume_error=abs(q['read_volume_mm3']-v)/v)
        print(q,'elapsed',round(time.time()-t0,1),flush=True)
        assert q['read_valid'] and q['solids']==3 and q['rel_volume_error']<1.e-5
        facts.append(q)
    (root/'验证/几何/牙体回读.json').write_text(json.dumps(facts,indent=2))
if __name__=='__main__':main()
