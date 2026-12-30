"""Reconstruct each pad's force-weighted axial centre and clearance using
the already recorded trajectories. Kinematics only. Radius and axial position
are weighted with the positive normal pressures; no mesh label enters control.
"""
import os,math,numpy as np,mujoco as mj,sys,json,csv
from pathlib import Path
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
here=Path(__file__).resolve().parent
sys.path[:0]=[str(here.parent),str(here.parent/'并行')]
from 同起点 import table,read,sha
def load(m,d,trial):
    with np.load(trial/'start/carry.npz')as a:mj.mj_setState(m,d,a['live'],mj.mjtState.mjSTATE_INTEGRATION)
    mj.mj_kinematics(m,d)
    s=d.body('socket')
    u=d.body('instrumented_tool').xmat.reshape(3,3)[:,2]
    v=d.body('ring').xmat.reshape(3,3)[:,2]
    assert np.max(abs(u+v))<1e-9 and np.max(abs(v-d.xaxis[22]))<1e-9
    return s.xpos.copy(),s.xmat.reshape(3,3)[:,2].copy()
def points(m):
    out=[]
    for joint in (18,13,9):
        cells=[]
        for body in m.jnt_bodyid[joint:joint+3]:
            vs=[]
            for j in np.flatnonzero(m.geom_bodyid==body):
                assert m.geom_type[j]==mj.mjtGeom.mjGEOM_MESH
                mid=m.geom_dataid[j];w=m.mesh_vertadr[mid]
                xyz=m.mesh_vert[w:w+m.mesh_vertnum[mid]].astype(float)
                R=Rotation.from_quat(m.geom_quat[j,[1,2,3,0]]).as_matrix()
                vs.append(xyz@R.T+m.geom_pos[j])
            allpoints=np.vstack(vs);cells.append((body,allpoints[ConvexHull(allpoints).vertices]))
        out.append(cells)
    return out
def swept(m,d,x,n,q,plate,parts):
    nsteps=len(q);assert nsteps>0
    coords=np.empty((nsteps,9,4));ids=[b for cells in parts for b,_ in cells]
    for i,v in enumerate(q):
        d.qpos[:]=v;mj.mj_kinematics(m,d)
        coords[i,:,:3]=n@d.xmat[ids].reshape(-1,3,3)
        coords[i,:,3]=(d.xpos[ids]-x)@n-plate
    low=np.full((nsteps,3),np.inf)
    for i,(_,v) in enumerate(k for group in parts for k in group):
        for j in range(0,nsteps,1024):
            s=coords[j:j+1024,i]
            low[j:j+len(s),i//3]=np.minimum(low[j:j+len(s),i//3],s[:,3]+(s[:,:3]@v.T).min(axis=1))
    return low
def qtl(z,w):
    ids=np.argsort(z);c=np.cumsum(w[ids])
    return [float(z[ids[np.searchsorted(c,c[-1]*f)]])for f in (.05,.50,.95)]
def slice_read(p,w,i,j,t='<f8'):
    a=np.memmap(p,t,'r').reshape(-1,w)
    return np.array(a[i:j],dtype=float)
def analyze(model,trial,p,phase,site):
    label=trial.name;file=trial/'start/live.mjb';assert sha(file)==read(trial/'manifest.json')['start/live.mjb']
    m=mj.MjModel.from_binary_path(str(file));d=mj.MjData(m)
    x,n=load(m,d,trial);parts=points(m)
    known=read(model/'model_provenance.json')
    plate=known['guide_and_flange']['z_mm'][1]
    f=p/'trace.csv.forces'
    rows=table(f);start=sum(int(a['steps'])for a in rows if 0<=int(a['index'])<phase)
    j=next(a for a in rows if int(a['index'])==phase)
    stop=start+int(j['steps']);count=stop-start
    assert j['act']in ('6','5')
    a=slice_read(p/'2.f64',22,start,stop)
    b=slice_read(p/'digits.f32.contact',30,start,stop,'<f4')[:,:27].reshape(-1,3,9)[:,::-1]
    c=slice_read(p/'digits.f32.split',24,start,stop,'<f4').reshape(-1,3,8)[:,::-1]
    poses=p/'trace.csv.poses'
    if start:
        q=slice_read(poses,31,start-1,stop-1)[:,1:]
    else:
        q=slice_read(poses,31,0,stop-1)[:,1:]
        # The first recorded pose is post-step. Do not invent the pre-pose.
        count-=1;a=a[1:];b=b[1:];c=c[1:]
    history=slice_read(p/'thread.f64',18,stop-count,stop)
    assert len(a)==len(q)==len(c)==len(b)==len(history)==count
    assert np.max(abs(q[1:,28]-a[:-1,2]))<1.e-10
    w=a[:,[17,11,5]]
    singles=(w>0)&(a[:,[16,10,4]]==w)
    s=b[:,:,2]/np.maximum(w,1.e-20)+q[:,28,None]-.5
    assert np.max(abs(c[:,:,2]+c[:,:,3]+a[:,[20,14,8]]*.001))<1.e-6
    # Contact.hpp accumulates height and torque along the body axis. The
    # nut's torque axis is reversed; CAD axial datum is at .5 mm nominal play.
    features=-c[:,:,2];friction=-c[:,:,3];mom=(features+friction).sum(axis=1)
    net=np.cumsum(np.r_[0.,mom]);avg=(net[768:]-net[:-768])/768
    best=int(np.argmax(avg));sl=slice(best,best+768)
    broad=swept(m,d,x,n,q,plate,parts)
    remain=15.0114-history[:,16]
    flange=a[:,[21,15,9]]
    metrics=[]
    for finger in range(3):
        valid=singles[:,finger];weight=w[valid,finger];xx=s[valid,finger]
        line=dict(finger=finger+1,unique_rows=int(valid.sum()),peak_fixture_N=float(flange[:,finger].max()),
            fixture_steps=int(np.sum(flange[:,finger]>0)),plane_bound_min_mm=float(broad[:,finger].min()),
            translated_to_stop_plane_bound_mm=float((broad[:,finger]-remain).min()),
            signed_normal_moment_Nm=float(features[sl,finger].mean()),signed_friction_moment_Nm=float(friction[sl,finger].mean()))
        if len(weight):
            low,high=(7.2517,20.0279) if label.startswith('TE')else(7.54,15.88)
            line.update(center_q05_q50_q95_mm=qtl(xx,weight),exposure_Ns=float(weight.sum()/7680),
                        weighted_pad_fraction=float(b[valid,finger,0].sum()/weight.sum()),
                        fraction_with_centroid_well_inside=float(weight[(xx>low+.1)&(xx<high-.1)].sum()/weight.sum()),
                        fraction_with_centroid_near_back_edge=float(weight[abs(xx-high)<=.1].sum()/weight.sum()),
                        force_weighted_slip_mm_s=float(b[valid,finger,7].sum()/weight.sum()))
        metrics.append(line)
    result=dict(case=label,mode=p.name,index=phase,samples=count,initial_pose_omitted=not start,normal_axis_check=sha(model/'physics/pressure.hpp'),
        source=sha(file),input=sha(f),observer=sha(Path(__file__)),scored=False,plate_mm=plate,
        torque_peak100_Nm=float(max(avg)),torque_peak100_step=best+stop-count,contact=metrics,
        trace={k:sha(p/k)for k in ['2.f64','trace.csv.poses','thread.f64','digits.f32.contact','digits.f32.split']})
    site.mkdir(exist_ok=True,parents=True)
    (site/f'{label}_{p.name}_{phase}.json').write_text(json.dumps(result,indent=1,ensure_ascii=False,allow_nan=False)+'\n')
    print(label,p.name,phase,'centres',[round(q['center_q05_q50_q95_mm'][1],3) if q['unique_rows']else None for q in metrics],
        'clearance',np.round([q['translated_to_stop_plane_bound_mm']for q in metrics],3),'normal/friction',round(features[sl].sum()/768,3),round(friction[sl].sum()/768,3),flush=True)
if __name__=='__main__':
    assert __debug__
    z,site=map(Path,sys.argv[1:3]);root=z/'新策略'
    for k,sub,i in [('C_L01','C_L01/repeat',133),('C_L01','测高/C_L01/lower',133),('C_L01','握位/C_L01/rib5',133),
        ('C_L01','握位/C_L01/shoulder5',133),('C_L01','终检版/片段/C_L01',135),('A_L05','低载/A_L05/light',165),
        ('A_L05','握位/A_L05/shoulder5',163),('B_L05','未许可复验/B_L05/shoulder5',208),('TE_L09','握位/TE_L09/shoulder5',223)]:
        analyze(z/'构建'/k.split('_')[0]/'模型',z/'记录'/k,root/sub,i,site)
