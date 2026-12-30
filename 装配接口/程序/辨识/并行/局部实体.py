"""Inspect the high normal-sum pair against the original, *separate* STEP
solids at the pre-step pose. The poses are not changed. No nominal force is
replaced by a magnitude inferred from a geometric gap."""
from pathlib import Path
import os,csv,sys,json,subprocess as sp,hashlib
import numpy as np
def dump(file,value):file.write_text(json.dumps(value,indent=1,ensure_ascii=False,allow_nan=False)+'\n')
def read(f):return json.loads(f.read_text())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def test(w):
    from OCP.gp import gp_Dir,gp_Pnt,gp_Lin
    from OCP.IntCurvesFace import IntCurvesFace_ShapeIntersector
    from OCP.BRep import BRep_Tool
    import cadquery as cq
    info=read(w/'input.json');poses=info['poses']
    p=next(r for r in poses if r['step']==1478978)
    items=read(w/'local.json')
    def load(f):
        obj=cq.importers.importStep(str(f)).val();assert obj.isValid()
        inter=IntCurvesFace_ShapeIntersector();inter.Load(obj.wrapped,1.e-8)
        tol=max(float(BRep_Tool.Tolerance_s(z.wrapped))for g in [obj.Vertices(),obj.Edges(),obj.Faces()]for z in g)
        return inter,tol
    def dists(inter,x,n):
        a=gp_Lin(gp_Pnt(*x.tolist()),gp_Dir(*n.tolist()));inter.Perform(a,-3.,3.)
        assert inter.IsDone()
        return sorted([float(inter.WParameter(k))for k in range(1,inter.NbPnt()+1)])
    ring,tol=load(info['ring']);res=[]
    for item in items:
        key=item['part'];hand,th=load(w/(key+'.step'))
        J=np.linalg.inv(np.array(p['transforms'][key]));n=np.array(item['n']);x=np.array(item['x'])
        u=np.cross(n,np.eye(3)[np.argmin(abs(n))]);u/=np.linalg.norm(u);v=np.cross(n,u)
        rows=[]
        for i in [0,-.005,.005,-.025,.025,-.1,.1]:
            for j in [0,-.005,.005,-.025,.025,-.1,.1]:
                pt=x+i*u+j*v;pj=J[:3,:3]@pt+J[:3,3]
                a=dists(hand,pj,J[:3,:3]@n);b=dists(ring,pt,n)
                if not a or not b:continue
                x0=min(a,key=abs);x1=min(b,key=abs)
                # Signed difference on this ray only; not a penetration depth.
                rows.append([i,j,x0,x1,x1-x0])
        main=next((r for r in rows if r[0]==r[1]==0),None)
        res.append(dict(part=key,line0=main,proxy_gap_mm=item['gap'],rays=len(rows),negative=sum(y[-1]<0 for y in rows),positive=sum(y[-1]>0 for y in rows),ring_max_tolerance_mm=tol,part_max_tolerance_mm=th,grid=rows))
        print(key,main,len(rows),th,tol,flush=True)
    dump(w/'rays.json',res)
def setup(w,cq,dest):
    import mujoco as mj
    p=w/'原件';info=read(p/'input.json');rec=read(w/'input.json')
    m=mj.MjModel.from_binary_path(str(w/rec['trial']/'start/live.mjb'));d=mj.MjData(m)
    data=read(dest/'多点/TE_L25.json');assert data['source']==rec
    with (w/'replay/1/contacts.csv').open()as fp:
        rows=[x for x in csv.DictReader(fp)if int(x['tick'])==rec['raw_peak_normal']-rec['start']]
    assert len(rows)==2
    ref=np.load(w/'poses_118.npy')[rec['raw_peak_normal']-1-(rec['start']-3),1:]
    stat=[]
    for row in rows:
        d.qpos[:]=[float(row['q'+str(i)])for i in range(m.nq)];assert np.array_equal(d.qpos,ref)
        mj.mj_kinematics(m,d);ring=d.body('ring')
        R=ring.xmat.reshape(3,3)@np.diag([-1.,1.,-1.]);origin=ring.xpos+.5*R[:,2]
        x=R.T@(np.array([float(row[k])for k in ['x_mm','y_mm','z_mm']])-origin)
        n=R.T@np.array([float(row[k])for k in ['nx','ny','nz']])
        key='p0058'if 'p0058'in row['hand']else 'p0059'
        stat.append(dict(part=key,x=x.tolist(),n=n.tolist(),gap=float(row['gap_um'])*.001))
    dump(p/'local.json',stat)
    sp.run([cq,'-Bu',Path(__file__).resolve(),'internal',p],check=True,env={k:v for k,v in os.environ.items()if k not in ('PYTHONPATH','PYTHONHOME')})
    full=read(p/'output.json');assert len(full)==len(info['poses'])
    for x in full:
        for part in x['distances'].values():part.pop('hand');part.pop('connector')
    meta=read(p/'meta.json')
    meta.update(work=sha(Path(__file__)),distances=full,worker=sha(Path(__file__).resolve().parent.parent/'读实体.py'),near=read(p/'rays.json'))
    dump(dest/'多点/TE_L25_单件距离.json',meta)
if __name__=='__main__':
    assert __debug__
    if sys.argv[1]=='internal':test(Path(sys.argv[2]))
    else:setup(Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3]))
