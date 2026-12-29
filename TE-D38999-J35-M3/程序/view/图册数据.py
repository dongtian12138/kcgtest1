"""Extract the M3 assembly, elastic blade shapes and bench trajectory for an offline inspection.
The common 22D insert has the same unit-cell calculation as J599 C.
"""
from pathlib import Path
import json,sys,gzip,math
import numpy as np
G=Path(__file__).resolve().parents[2]
H=G.parent/'J599-R2'
sys.path[:0]=[str(G/'模型'),str(H/'模型'),str(H/'程序/view')]
from te38999 import config,data
from te38999.detent import blade_section,state,L
from te38999.dynamics import initial
from scipy.interpolate import CubicSpline
import 几何包 as shared
from 检具数据 import cells
M=G/'构建/mesh'
def blade():
    # The CAD is at theta=0, already preloaded by both rows.
    # Map inner and outer material points to the nonlinear pressure stations.
    points=np.load(M/'P26_blades.npz')['v'].astype(float)
    x,y,s=points.T
    t=np.rint(np.arctan2(y,x)*3/(2*math.pi))*2*math.pi/3.
    u=x*np.cos(t)+y*np.sin(t);v=-x*np.sin(t)+y*np.cos(t)
    A=s<sum(L['blade_stations'])*.5
    pose=state(0.)
    sample=np.linspace(0.,.45,49)
    motion=np.zeros((len(sample),len(x),2))
    for a,d in [(A,pose['lift_1_mm']),(~A,pose['lift_2_mm'])]:
        sides=[]
        for face in (0,1):
            p=blade_section(d,face)
            sides.append(np.interp(abs(v),p[:,1],p[:,0]))
        idx=(abs(u-sides[0])>abs(u-sides[1])).astype(int)
        for k in (0,1):
            sel=a&(idx==k)&(abs(v)<L['halfspan']-.003)
            q=blade_section(d,k);r=np.interp(abs(v[sel]),q[:,1],np.arange(len(q)))
            def loc(z):
                X,Y=blade_section(z,k).T
                Y=Y+(L['halfspan']-Y[-1])*(Y/Y[-1])**8
                return np.interp(r,np.arange(len(X)),X),np.interp(r,np.arange(len(Y)),Y)
            x0,y0=loc(d)
            for i,value in enumerate(sample):
                dx,dy=loc(value);dx-=x0;dy-=y0
                dy*=np.sign(v[sel])
                motion[i,sel,0]=dx*np.cos(t[sel])-dy*np.sin(t[sel])
                motion[i,sel,1]=dx*np.sin(t[sel])+dy*np.cos(t[sel])
    ref=np.loadtxt(data/'力学/ratchet.csv',skiprows=1,delimiter=',')
    return dict(levels=len(sample),travel=.45,vertex=len(x),delta=shared.write(np.rint(1.e4*motion).astype('<i2')),
        duty=shared.write(np.array(ref[:,[0,1,2,3,4,5,6,7]],dtype='<f4')),n=len(ref),seam=sum(L['blade_stations'])*.5)
def main(folder):
    shared.mesh=M;shared.full=folder;shared.base=json.loads((H/'模型/parts.json').read_text())
    for p in json.loads((data/'parts.json').read_text()):
        shared.add(p,p['name']in ['P26_pin','S20_leaf','S20_hood','S20_sleeve'])
    # Common cell display from the two interchangeable /58 and /56 inserts.
    # Use an independent base for the loaded aperture.
    import 检具数据 as cell
    cell.root=H
    start=len(shared.mapping)
    cells(shared.mapping,shared.write,[None,None,folder])
    assert len(shared.mapping)>start
    a=np.genfromtxt(G/'验证/力学/整圈/完整记录.csv',names=True,delimiter=',')
    names=['t','D','setback','theta','drive','lip','seal','normal_seat','pin_pairs','pin_axial','clutch_moment']
    v=np.column_stack([a[k]for k in names]);first=np.zeros(len(names));first[1:4]=initial()
    seq=np.vstack([first,v]);cycle=dict(t=shared.write(seq.astype('<f4')),n=len(seq),duration=float(a['t'][-1]),fields=names)
    tbl=np.loadtxt(data/'力学/leaf_deflections.csv',delimiter=',',skiprows=1)
    axis=[float(k)for k in (data/'力学/leaf_deflections.csv').read_text().splitlines()[0].split(',')[1:]]
    p=np.loadtxt(data/'力学/pin.csv',delimiter=',',skiprows=1)
    model=np.c_[p[:,1],p[:,2]+p[:,5],p[:,2]-p[:,6],tbl[:,1:]]
    pins=dict(stations=axis,start=float(tbl[0,0]),step=float(tbl[1,0]-tbl[0,0]),n=len(tbl),width=model.shape[1],v=shared.write(model.astype('<f4')))
    obj=dict(parts=shared.mapping,config=config,blade=blade(),rig=dict(pins=pins,cycle=cycle))
    (M/'atlas.json').write_text(json.dumps(obj,separators=(',',':'),ensure_ascii=False))
    (M/'atlas.bin.gz').write_bytes(gzip.compress(shared.buf,compresslevel=5,mtime=0))
    print('M3',len(shared.mapping),'parts with local views. Vertices',sum(k['v'][1]//3 for k in shared.mapping),'bytes',len(shared.buf))
if __name__=='__main__':main(sys.argv[1]if len(sys.argv)>1 else 'lip_populated10_n400')
