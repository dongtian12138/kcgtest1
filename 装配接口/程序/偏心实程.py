"""Audit the SATURATED or off-axis cases actually seen during full ground assembly.
No poses are revealed to the controller. The sampled fixture is read from the
live start state, including its mocap transform. Positions use the beginning of
the integration step, as do the engine's pressure readings.
"""
import os,sys,json,argparse,hashlib,csv
from pathlib import Path
import numpy as np,mujoco as mj
from scipy.spatial.transform import Rotation
from 物理回读 import read,home,compile_query,sha
sys.path.insert(0,str(home.parent/'J599-R2/模型'))
from j599.pair import cell,B
from j599 import read_axes
axes=np.c_[read_axes(),np.zeros(B['count'])]
tip=B['pin_z']
def poses(path,partial):
    a=mj.MjModel.from_binary_path(str(path/'start/live.mjb'))
    with np.load(path/'start/carry.npz',allow_pickle=False)as f:state=f['live']
    d=mj.MjData(a);mj.mj_setState(a,d,state,mj.mjtState.mjSTATE_INTEGRATION);mj.mj_kinematics(a,d)
    ref=d.body('socket');rot=Rotation.from_matrix(ref.xmat.reshape(3,3)).inv()
    start=d.time;first=np.r_[start,d.qpos]
    col=int(a.joint('payload').qposadr[0])+1
    fn=path/'finish/trajectory.csv.poses'
    assert partial or fn.stat().st_size%(8*(1+a.nq))==0
    n=fn.stat().st_size//(8*(1+a.nq))
    data=np.memmap(fn,dtype='<f8',shape=(n,1+a.nq),mode='r')
    dt=data[0,0]-start
    ticks=np.rint((data[:,0]-start)/dt)
    assert np.all(np.diff(ticks)==1)and ticks[0]==1
    def get(i):
        q=data[np.maximum(0,i-1),col:col+7].copy()
        q[i==0]=first[col:col+7]
        pos=rot.apply(q[:,:3]-ref.xpos)
        A=rot*Rotation.from_quat(q[:,3:7],scalar_first=True)
        return pos,A
    if not partial:
        s=path/'finish/trajectory.csv'
        b=np.loadtxt(s,delimiter=',',skiprows=1,usecols=(0,4,5,6,7,8,9))
        i=np.rint((b[:,0]-start)/dt).astype(int)-1
        p,r=get(i)
        err=[float(np.max(abs(p-b[:,1:4]))),float(np.max(abs(r.as_euler('XYZ')-b[:,4:7])))]
        assert err[0]<1.e-6 and err[1]<1.e-7,err
    else:err=None
    return n,data[:,0],get,err
def holes(P,Q):
    a=Q.as_matrix();r=P[:,None]+axes@a.transpose(0,2,1)
    z=a[:,:,2]
    D=-r[:,:,2];cen=np.clip((D-2.24)/z[:,2:3],tip,B['pin_support'])
    # Eccentricity at the working section, expressed in the fixed socket.
    base=r[:,:,:2]-axes[None,:,:2];xy=base+cen[:,:,None]*z[:,None,:2]
    return D+(1.-z[:,2:3])*tip,xy,base,z
def sample(asset,path,out,partial=False):
    m=read(asset/'model_provenance.json');assert m['metal_pairs']==128
    t,times,get,err=poses(path,partial)
    distance=np.zeros(t);max_tip=np.zeros(t);depth=np.zeros(t);peak_tilt=np.zeros(t);angle=np.zeros(t)
    cuts=np.array([0.,.020,.040,.045,.065,.120,1.e4])
    bins=np.zeros(len(cuts)-1,dtype=np.int64);tightest=np.full(128,-1.)
    for i in range(0,t,1536):
        j=np.arange(i,min(i+1536,t))
        pos,Q=get(j);depth[j]=-pos[:,2]
        usable=depth[j]>=11.3
        if not usable.any():continue
        j=j[usable]
        D,xy,base,z=holes(pos[usable],Q[usable])
        e=np.linalg.norm(xy,axis=2)
        live=D>=11.33
        if not live.any():continue
        e[~live]=-1.
        distance[j]=e.max(axis=1)
        max_tip[j]=np.linalg.norm((base+tip*z[:,None,:2]),axis=2).max(axis=1)
        peak_tilt[j]=np.arcsin(np.linalg.norm(z[:,:2],axis=1))
        angle[j]=Q[usable].as_euler('XYZ')[:,2]
        tightest=np.maximum(tightest,e.max(axis=0))
        # Counts cover every engaged step and every enabled terminal, not independent trials.
        v=e[(D>=11.77)&live]
        n=np.array([(v>=r).sum()for r in cuts])
        bins+=n[:-1]-n[1:]
    k=distance>0.;r=depth>=11.77
    sampleid=[int(np.argmin(abs(depth-d)))for d in (11.7,11.81,11.89,11.94,12.04,12.21,13.,14.1,14.58,14.8) if d<=max(depth)]
    if k.any():sampleid.append(int(np.argmax(distance)))
    if r.any():sampleid.extend([int(np.argmax(np.where(r,distance,-1))),int(np.argmax(np.where(r,peak_tilt,-1)))])
    sampleid=sorted(set(sampleid+[int(np.argmax(depth)),t-1]))
    info=dict(case=path.name,kind=m['target'],steps=t,registered_errors_mm_rad=err,
       pose_file_sha256=None if partial else sha(path/'finish/trajectory.csv.poses'),body_max_mm=float(depth.max()),
       samples_after_11_77=int(r.sum()),peak_eccentricity_mm_after_11_77=float(distance[r].max()) if r.any()else None,
       peak_eccentricity_mm_near_leaves=float(distance.max()),peak_tip_offset_mm=float(max_tip.max()),
       peak_tilt_deg=float(np.rad2deg(peak_tilt.max())),peak_abs_yaw_deg=float(np.rad2deg(abs(angle).max())),
       bins_mm=cuts[:-1].tolist(),per_pin_per_step_counts=bins.tolist(),total=int(bins.sum()),chosen_steps=sampleid)
    print(json.dumps(info),flush=True)
    if partial:return
    assert k.any()and r.any()
    sel=np.array(sampleid)
    pos,Q=get(sel);D,xy,base,z=holes(pos,Q)
    v=Q.as_rotvec()
    lib,err,query=compile_query(asset)
    packets=np.c_[-pos[:,2],-v[:,2],v[:,0:2],pos[:,:2]]
    calc=query(packets)
    rows=[]
    for i,j in enumerate(sampleid):
        # Include each pin's lateral motion along the length of its shaft.
        # This reference keeps the first-order tilt terms and uses a finer
        # contact mesh. Its inputs are the actual simulated poses.
        p=[cell(di,offset=b,tilt=z[i,:2],port=True,ndiv=3,tangent_mm=.0009 if di<12.26 else .002)
              for di,b in zip(D[i],base[i])]
        assert all(not q['blocked']for q in p)
        law=np.array([q['port']for q in p])
        held=law.sum(axis=(0,1))
        ref=np.r_[-held[:2],held[2],np.linalg.norm(law[:,1:,:2],axis=2).sum(),
                  np.linalg.norm(law[:,0,:2],axis=1).sum()]
        obs=np.r_[calc[i,5:8]+calc[i,10:13],calc[i,14],calc[i,9]]
        row=dict(step=j,time_s=float(times[j]),depth_mm=float(depth[j]),max_offset_mm=float(distance[j]),tilt_deg=float(np.rad2deg(peak_tilt[j])))
        for k1,f,u in zip(['Fx','Fy','axial_elastic','sum_clip','sum_wall'],ref,obs):
            row.update({k1+'_ref_N':float(f),k1+'_group_N':float(u),k1+'_abs_N':float(abs(f-u))})
        rows.append(row)
    info['rechecked_frames']=len(rows)
    info['max_error_N']={key:max(d[key]for d in rows)for key in rows[0]if key.endswith('_abs_N')}
    out.mkdir(exist_ok=True,parents=True)
    with (out/(path.name+'_姿态.csv')).open('w',encoding='utf-8-sig')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
    (out/(path.name+'_姿态.json')).write_text(json.dumps(info,indent=2))
    print(info['max_error_N'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('build',type=Path);p.add_argument('run',type=Path)
    p.add_argument('--partial',action='store_true');p.add_argument('--out',type=Path,default=home/'验证/地面')
    a=p.parse_args();sample(a.build.resolve(),a.run.resolve(),a.out,a.partial)
