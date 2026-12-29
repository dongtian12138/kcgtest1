"""Independent STEP residuals, expressed on read-back NURBS faces in cylindrical coordinates."""
from pathlib import Path
import sys,math
import numpy as np
import cadquery as cq
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"模型"))
from j599.helix import *
from j599 import data
def error(t,pts):
    x,y,z=pts.T
    r=np.hypot(x,y)
    q=(z-h*np.arctan2(y,x)-t.phase+P/2)%P-P/2
    f=np.array([r-t.minor,t.major-r,(q+t.width(r))*math.sqrt(3)/2,(t.width(r)-q)*math.sqrt(3)/2,z-t.zlo(r),t.zhi(r,q)-z])
    if t.outer:f[5]*=r/h/np.sqrt(1+(r/h*t.slope/t.span)**2)
    return np.min(f,axis=0),f
def inspect(s,t,ns=70):
    all_r=[]
    for i,face in enumerate(s.Faces()):
        u1,u2,v1,v2=face._uvBounds()
        us=np.linspace(u1,u2,ns);vs=np.linspace(v1,v2,ns)
        g=face._geomAdaptor()
        pts=np.array([g.Value(a,b).Coord() for a in us for b in vs])
        d,f=error(t,pts)
        all_r.extend(d)
        k=np.median(abs(f),axis=1).argmin()
        print(i,k,'p50 95 100 (um)',np.round(np.percentile(abs(d)*1e3,[50,95,100]),6),'min/max',round(f[k].min()*1.e3,5),round(f[k].max()*1.e3,5),'at',np.round(pts[np.argmax(abs(d))],5))
    return np.array(all_r)
if __name__=='__main__':
 for k,t in zip(['external','internal'],pair()):
    f=data/'CAD'/('Tooth_'+k+'.step')
    if not f.exists(): continue
    s=cq.importers.importStep(str(f)).solids().val()
    print(k,'vol',s.Volume(),t.volume());inspect(s,t)

