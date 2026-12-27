"""Compare exact coaxial clearance with an independent triangle collider and radial measurements."""
from pathlib import Path
import numpy as np
import fcl,trimesh,math,sys,os,json,time,csv
from j599 import data,config
from j599.helix import *
from j599.gauge import Clearance
from j599.facets import slice_tooth,write_pair,read_pair
out=data.parent/'验证/几何'
class Pair:
    def __init__(self,surfaces):
        self.objects=[]; self.store=[]
        for v,f in surfaces:
            o=fcl.BVHModel()
            o.beginModel(len(f),len(v));o.addSubModel(np.ascontiguousarray(v),np.ascontiguousarray(f,dtype=np.int32));o.endModel()
            self.store.append(o)
            self.objects.append(fcl.CollisionObject(o))
        self.request=fcl.CollisionRequest(num_max_contacts=1,enable_contact=False)
    def collide(self,D,psi,tilt=(0.,0.),xy=(0.,0.)):
        s,c=np.sin(-psi),np.cos(-psi)
        q=np.array([[c,-s,0],[s,c,0],[0,0,1.]])
        if tilt[0]!=0. or tilt[1]!=0.:
            from scipy.spatial.transform import Rotation
            q=Rotation.from_rotvec([*tilt,0.]).as_matrix()@q
        self.objects[1].setTransform(fcl.Transform(q,np.array([*xy,-D])))
        return bool(fcl.collide(*self.objects,self.request,fcl.CollisionResult()))
    def near(self,D,psi,fromlow=True,eps=0.01,n=11,**args):
        side=1 if fromlow else -1
        lo,hi=D-eps*side,D+eps*side
        if self.collide(lo,psi,**args) or not self.collide(hi,psi,**args):
            raise ValueError(('Unbracketed',D,psi,lo,hi,fromlow))
        for _ in range(n):
            m=(lo+hi)/2
            if self.collide(m,psi,**args):hi=m
            else:lo=m
        return (lo+hi)/2
def hausdorff(a,v,f):
    # Residual at polygon interior points. Includes front and rear boundaries.
    q=v[f]
    p=np.vstack([q.mean(axis=1),.5*(q[:,0]+q[:,1]),.5*(q[:,1]+q[:,2]),.5*(q[:,2]+q[:,0])])
    x,y,z=p.T;r=np.hypot(x,y)
    d=(z-h*np.arctan2(y,x)-a.phase+P/2)%P-P/2
    f=np.array([r-a.minor,a.major-r,(d+a.width(r))*math.sqrt(3)/2,(a.width(r)-d)*math.sqrt(3)/2,z-a.zlo(r),a.zhi(r,d)-z])
    f[4]/=math.sqrt(1+(a.relief/a.span if a.outer else a.slope/a.span)**2)
    if a.outer:f[5]*=r/h/np.sqrt(1+(r/h*a.slope/a.span)**2)
    else:f[5]/=math.sqrt(1+(a.relief/a.span)**2)
    return np.percentile(abs(np.min(f,axis=0))*1000,[50,95,100])
def detail(t,v,f):
    m=trimesh.Trimesh(v,f,process=False)
    assert m.is_volume and m.is_watertight and m.is_winding_consistent and m.euler_number==6
    return dict(vertices=len(v),faces=len(f),components=3,watertight=True,
         volume_mm3=m.volume,volume_rel_error=(m.volume/(3*t.volume())-1),min_area_mm2=m.area_faces.min(),
         residual_um_p50_p95_max=hausdorff(t,v,f).tolist())
def sample(A,c=36):
    rows=[]
    for j in range(c):
        psi=math.radians((j+.319)*120/c);g=A.intervals(psi)
        rows.append((psi,g[0][0],True,'front'))
        b=min([(i,x) for i,x in enumerate(g) if x[0]>12.5])[0]
        rows.extend([(psi,g[b][0],True,'advance'),(psi,g[b-1][1],False,'reverse')])
    return rows
def writecsv(f,rows):
    with f.open('w',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
    g=Clearance()
    report=[];results=[];meta=[]
    for step in [1.,.5,.25]:
        t0=time.time();q=[slice_tooth(x,step) for x in pair()]
        dest=data/'表面'/('threads_%.2f.bin'%step); write_pair(dest,q)
        vv=list(read_pair(dest))
        for i,(v,f) in enumerate(vv):
            assert np.array_equal(v,q[i][0]) and np.array_equal(f,q[i][1])
            m=detail(pair()[i],v,f)
            if step==.50:
                fmt=lambda x: 'BB_external' if not x else 'DD_internal'
                trimesh.Trimesh(v,f,process=False).export(str(data/'表面'/(fmt(i)+'.stl')))
            print(step,i,m['faces'],np.round(m['residual_um_p50_p95_max'],5),flush=True)
            meta.append(dict(step_deg=step,kind=['BB','DD'][i],**m))
        fc=Pair(vv);errors=[]
        for psi,D,s,tag in sample(g):
            z=fc.near(D,psi,s)
            e=1.e3*(z-D);errors.append(e)
            results.append(dict(phase_deg=math.degrees(psi),step_deg=step,side=tag,analytic_mm=D,mesh_mm=z,error_um=e))
        rng=np.random.default_rng(261220)
        stats=dict(count=0,wrong=0,overlap=0,clear=0)
        for _ in range(96):
            D=rng.uniform(6.62,15.1);angle=rng.uniform(-2*math.pi,2*math.pi)
            physical=g.signed(D,angle)<0
            fact=fc.collide(D,angle)
            stats['count']+=1;stats['wrong']+=int(fact!=physical)
            stats['overlap' if physical else 'clear']+=1
        report.append(dict(step_deg=step,random=stats,n_checks=len(errors),abs_um=np.percentile(abs(np.array(errors)),[50,95,100]).tolist()))
        print(report[-1],'elapsed',time.time()-t0,flush=True)
        writecsv(out/'螺纹离散误差.csv',results)
    m=dict(method='convex projection vs python-fcl, NOT assembly simulation',steps=report,mesh=meta,
           axial_backlash_mm=g.backlash,flank_lost_deg=g.backlash*360/LEAD,axial_resolution_um=1000*.010/(2**11))
    (out/'螺纹几何.json').write_text(json.dumps(m,indent=2))
    assert all(x['random']['wrong']==0 for x in report) and report[-1]['abs_um'][-1]<1.
if __name__=='__main__':main()
