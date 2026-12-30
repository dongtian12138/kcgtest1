"""Check translation from the measured section to 6 mm at fixed axes.
Compute the maximum common inscribed radius over the entire translation
of each convex pair, rather than only testing their final coordinates.
Only the pilot and five keys against the socket walls are included.
"""
import os,io,json,csv,sys,zipfile,hashlib,argparse
from pathlib import Path
import numpy as np,mujoco as mj
from scipy.optimize import linprog
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from 整程 import read,sha
def mesh(m,g):
    index=m.geom_dataid[g]
    assert m.geom_type[g]==mj.mjtGeom.mjGEOM_MESH and m.geom_margin[g]==m.geom_gap[g]==0.
    i=m.mesh_vertadr[index];v=m.mesh_vert[i:i+m.mesh_vertnum[index]].astype(float)
    return m.geom_pos[g]+v@Rotation.from_quat(m.geom_quat[g][[1,2,3,0]]).as_matrix().T
def plane(v):
    h=ConvexHull(v);a=h.equations
    assert np.max(abs(np.linalg.norm(a[:,:3],axis=1)-1))<1.e-9
    return a[:,:3].copy(),-a[:,3].copy()
def setup(m):
    n=mj.mj_name2id(m,mj.mjtObj.mjOBJ_BODY,'socket')
    idx=[i for i in range(m.ngeom)if m.geom_bodyid[i]==n and m.geom(i).name.startswith('wall')]
    assert len(idx)==930
    w=[mesh(m,j)for j in idx]
    middle=np.array([a[:,:2].mean(0)for a in w]);norm=middle/np.linalg.norm(middle,axis=1)[:,None]
    lo=np.array([a.min(0) for a in w]);hi=np.array([a.max(0)for a in w]);support=np.array([np.min(u[:,:2]@v)for u,v in zip(w,norm)])
    key={}
    for name in ['pilot','key0','key1','key2','key3','key4']:
        g=m.geom(name).id
        assert m.geom_bodyid[g]==m.body('instrumented_tool').id
        v=mesh(m,g);key[name]=v,plane(v)
    return (norm,support,lo,hi,[plane(v)for v in w],[m.geom(int(j)).name for j in idx]),key
def sweep(data,R,p,goal):
    (norm,limit,low,high,faces,names),items=data
    length=p[2]+goal;assert length>=-1e-9
    length=max(0.,float(length))
    solutions=[];culled=0;eps=1.e-6
    for name,(v,(u,c))in items.items():
        shape=v@R.T+p;mx=shape.max(0);mn=shape.min(0);mn[2]-=length
        keep=np.all((low<=mx+2*eps)&(high>=mn-2*eps),axis=1)
        ids=np.flatnonzero(keep)
        if len(ids):
            # The radial support plane has no axial component, so the
            # largest projection is identical along the whole path.
            ids=ids[(shape[:,:2]@norm[ids].T).max(0)+2*eps>=limit[ids]]
        culled+=len(faces)-len(ids)
        a=u@R.T;b=c+a@p
        for i in ids:
            q,h=faces[i]
            A=np.r_[np.c_[q,np.zeros(len(q)),np.ones(len(q))],np.c_[a,a[:,2],np.ones(len(a))]]
            B=np.r_[h,b]
            lp=linprog([0,0,0,0,-1],A_ub=A,b_ub=B,bounds=[(None,None)]*3+[(0,length),(None,None)],
                method='highs-ds',options={'primal_feasibility_tolerance':1e-8,'dual_feasibility_tolerance':1e-8})
            if not lp.success:raise ValueError((name,i,lp.message))
            breach=np.max(A@lp.x-B)
            assert breach<eps
            r=float(lp.x[-1])
            solutions.append(dict(part=name,cell=names[i],radius_mm=r,travel_mm=lp.x[3],violation_mm=max(0.,float(breach))))
    assert culled+len(solutions)==6*930
    winner=max(solutions,key=lambda a:a['radius_mm'])if solutions else None
    y=max((u['radius_mm']for u in solutions),default=-10.)
    return dict(distance_mm=length,pairs=5580,eliminated=int(culled),lp_count=len(solutions),largest=winner,
                status='clear'if y< -eps else 'overlap'if y>eps else 'borderline')
def run(archive,proof,trial=None,limit=48):
    tag=archive.name;ref=read(proof/'寻键'/(tag+'.json'));item=read(proof/'整程'/(tag+'.json'))
    assert ref['trial']==item['name']==tag and ref['run']==sha(archive/'result.json')
    assert ref['reason']==item['key_status'] and ref['gauge_mm']==6.
    if trial and (trial/'start/tap.npz').exists():raw=(trial/'start/tap.npz').read_bytes()
    else:
        with zipfile.ZipFile(archive/'短记录.zip')as f:raw=f.read(tag+'/start/tap.npz')
    assert hashlib.sha256(raw).hexdigest()==ref['tap_sha']
    with np.load(io.BytesIO(raw),allow_pickle=False)as m:
        q=dict(zip(m['columns'],m['values'].T))
    t=np.column_stack([q['pose_'+k]for k in 'xyzabc'])
    tick=np.rint(q['step']).astype(int)
    assert len(t)==ref['matched']and np.all(np.diff(tick)==8)
    src=archive/'start';scene=mj.MjModel.from_binary_path(str(src/'live.mjb'));d=mj.MjData(scene)
    manifest=read(archive/'manifest.json')
    for n in ('live.mjb','carry.npz'):assert sha(src/n)==manifest['start/'+n]
    with np.load(src/'carry.npz')as v:mj.mj_setState(scene,d,v['live'],mj.mjtState.mjSTATE_INTEGRATION)
    mj.mj_kinematics(scene,d);socket=d.body('socket');o=socket.xpos.copy();K=socket.xmat.reshape(3,3).copy()
    assert scene.joint('payload').qposadr[0]==21
    if trial and (trial/'start/poses.npy').exists():
        y=np.load(trial/'start/poses.npy',mmap_mode='r');idx=np.arange(len(y));poses=y
    else:
        with np.load(archive/'高频窗口.npz',allow_pickle=False)as a:
            idx=a['entry_rows'];poses=a['entry_pose']
    shared,i,j=np.intersect1d(idx+1,tick,return_indices=True)
    assert len(shared)>0
    residual=np.max(abs((poses[i,22:25]-o)@K-t[j,:3]))
    rot_error=np.max(abs(K.T@Rotation.from_quat(poses[i,25:29][:,[1,2,3,0]]).as_matrix()-Rotation.from_euler('XYZ',t[j,3:]).as_matrix()))
    assert max(residual,rot_error)<1.e-8
    local=np.flatnonzero(np.abs(np.rad2deg(t[:,5]))<ref['near_degrees'])
    assert len(local)==(ref['gauge']['count']if ref['gauge']else 0)
    good=[];angles=Rotation.from_euler('XYZ',t[:,3:]).as_matrix()
    for i in local:
        p=t[i,:3].copy();p[2]=-6.
        d.qpos[21:24]=o+K@p
        d.qpos[24:28]=Rotation.from_matrix(K@angles[i]).as_quat()[[3,0,1,2]]
        mj.mj_fwdPosition(scene,d)
        fail=False
        for a in d.contact:
            g,h=[scene.geom(int(x)).name for x in a.geom]
            if h.startswith('wall'):g,h=h,g
            if g.startswith('wall')and(h.startswith('key')or h=='pilot')and a.dist< -1.e-6:
                fail=True;break
        if not fail:good.append(i)
    assert len(good)==(ref['gauge']['clear']if ref['gauge']else 0),(tag,len(good),ref['gauge'])
    eligible=np.array([j for j in good if -t[j,2]<6.],dtype=int)
    chosen=eligible[np.linspace(0,len(eligible)-1,min(len(eligible),limit)).astype(int)]
    print(tag,len(local),len(good),len(eligible),len(chosen),len(shared),flush=True)
    fixed=setup(scene);cases=[]
    for i in chosen:
        record=sweep(fixed,angles[i],t[i,:3],6.)
        cases.append(dict(step=int(tick[i]),before_depth_mm=float(-t[i,2]),yaw_deg=float(np.rad2deg(t[i,5])),
           offset_mm=float(np.linalg.norm(t[i,:2])),tilt_deg=float(np.degrees(np.arccos(np.clip(angles[i,2,2],-1.,1.)))),**record))
    runs=[];groups=[]
    for index in good:
        if groups and index==groups[-1][-1]+1:groups[-1].append(index)
        else:groups.append([index])
    for g in groups:
        runs.append(dict(first_step=int(tick[g[0]]),last_step=int(tick[g[-1]]),count=len(g),span_s=(len(g)-1)/240))
    counter={s:sum(q['status']==s for q in cases)for s in ('clear','overlap','borderline')}
    report=dict(tag=tag,run_id=item['receipt']['trial_manifest'],sample=ref['tap_sha'],program=sha(Path(__file__)),
       actual=item['grade'],endpoint_frame_count=len(good),eligible=int(len(eligible)),near_frames=len(local),
       timing=runs,lp_samples=len(cases),checked_poses=len(shared),R_error=rot_error,position_error_mm=residual,counts=counter,
       diagnostics=cases,scope='Frozen pose guide and key geometry only. No change to motion or score.')
    out=proof/'连续导向';out.mkdir(exist_ok=True,parents=True)
    (out/(tag+'.json')).write_text(json.dumps(report,ensure_ascii=False,allow_nan=False,indent=1)+'\n')
    print(tag,counter,runs[:3],flush=True)
if __name__=='__main__':
    if not __debug__:raise SystemExit('verification requires assertions')
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('archive',type=Path);p.add_argument('proof',type=Path)
    p.add_argument('--trial',type=Path);p.add_argument('--limit',type=int,default=48)
    a=p.parse_args();run(a.archive.resolve(),a.proof.resolve(),a.trial,a.limit)
