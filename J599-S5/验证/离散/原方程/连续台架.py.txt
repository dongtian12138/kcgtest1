"""Free-body, captive-nut 3D dynamometer. Only forces and compliant drive inputs."""
import os,sys,hashlib,csv,math,json,time,argparse
from pathlib import Path
import numpy as np,ctypes as ct
sys.dont_write_bytecode=True
from 装载连续 import build,bench,mj,read
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root/'模型'))
from j599 import dynamics as D
te=False
names='time_s core_mm x_mm angle_rad speed_rad_s input_Nm thread_N shoulder_N pair_count min_thread_gap_mm n_thread detent_contact_N thrust_N seal_normal_N clip_normal_N shield_normal_N body_yaw_rad lateral_mm tilt_rad guide_N spin_rad intersections filled sheet projected covered drive_axial_N bore_N iterations solve_miss_N metal_mismatch_N open_force_N open_gap_mm friction_over_N work_J positive_work_J solver_steps accerr_N velerr_N gaperr_mms thrust_check_N thrust_target_N thrust_error_N thrust_open_N thrust_friction_excess_N cam_normal_Nm thread_Nm thrust_Nm cam_Nm pins_axial_N seal_axial_N shield_axial_N bore_axial_N constraint_spin_Nm smooth_spin_Nm relative_speed_rad_s play_speed_mms body_velocity_mms n_contacts n_rows'.split()
names+='reversing_seal_sites cam_phase_rad cam_rise_mm front_axial_N rear_axial_N ramp_axial_N x_in_mm spin_in_rad d_spin_rad jacobian_error cam_linearization_mm linear_open_N bearing_shear_work_J delta_bearing_energy_J stored_bearing_J bearing_work_J work_plus_delta_storage_J core_x_mm core_y_mm core_qw core_qx core_qy core_qz rear_free_gap_mm estimated_shield_radial_N estimated_shield_entry_N max_strip_offset_mm mean_strip_station_mm active_strips core_z_speed_mm_s resolved_shield_radial_N residual_shield_N resolved_clip_radial_N residual_clip_N peripheral_axial_N face_axial_N'.split()
names+='strip_work_J strip_du_J leaf_work_J leaf_du_J strip_worst_J leaf_worst_J shear_cone_N shear_return_N patch_springs strip_u_J leaf_u_J shear_open_N'.split()
assert len(names)==108
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def plan(rate=1.55,k=3500.,damping=30.,travel=6.95,force=3.,axial=.075):
    T=round(travel/rate,3)
    t,u=D.experiment(T,.001,k,damping,travel,force,axial)
    start=T+.77
    u[:,4]=np.where(t<.19+T,D.start_angle()+np.clip(rate*(t-.19),0.,travel),u[:,4])
    u[t>=start,4]=D.start_angle()+2*np.pi-np.clip((t[t>=start]-start)*rate,0.,2*np.pi+.32)
    return T,t,u
def motion(asset,m,d,fn,inputs,chunk_size=4096,log=None,checkpoints=None,history=None):
    """Carry all MuJoCo integration state, sleeve friction and 128 lip histories."""
    buf=ct.create_string_buffer(512);acc=[];off=0
    if history is None:history=np.ascontiguousarray(d.userdata[12:140],np.uint8)
    assert history.flags.c_contiguous and history.dtype==np.uint8 and history.shape==(128,)
    flags=mj.mjtState.mjSTATE_INTEGRATION
    state=np.zeros(mj.mj_stateSize(m,flags))
    mj.mj_getState(m,d,state,flags)
    if checkpoints is not None:
        checkpoints.mkdir(exist_ok=True,parents=True)
        code=Path(__file__).resolve()
        src=asset.parent.parent
        files=[asset,code,code.with_name('装载连续.py'),code.with_name('连续求解.cpp'),src/'data/grasp.xml',*sorted((src/'finish').glob('*.hpp')),*sorted((src/'physics').glob('*.hpp'))]
        signature=hashlib.sha256((str((mj.__version__,m.nq,m.nv,m.opt.timestep,chunk_size,os.getenv('BENCH_MAX_CLOSING_NM'),os.getenv('BENCH_KEEP_FREE')))+''.join(sha(f)for f in files)).encode()+state.tobytes()+history.tobytes()+inputs.tobytes()).hexdigest()
    while off<len(inputs):
        sample=np.ascontiguousarray(inputs[off:off+chunk_size],float)
        step=checkpoints/('chunk_%09d.npz'%off)if checkpoints is not None else None
        if step is not None and step.is_file():
            with np.load(step,allow_pickle=False)as z:
                if z['signature'].item()!=signature:raise RuntimeError('Checkpoint belongs to a different model or input. Use a new output folder.')
                a=z['trace'];count=len(a);history[:]=z['history']
                mj.mj_setState(m,d,z['state'],flags)
                assert 0<count<=len(sample) and abs(d.time-a[-1,0])<1e-10
        else:
            arr=np.zeros((len(sample),len(names)),np.float64)
            count=fn(m._address,d._address,os.fsencode(asset),len(sample),sample.ctypes.data,arr.ctypes.data,buf,history.ctypes.data)
            if buf.value or count<=0:raise RuntimeError((off+count,d.time,buf.value.decode(errors='replace'),d.qpos.tolist()))
            a=arr[:count]
            if not np.isfinite(a).all():raise RuntimeError('nonfinite trace')
            if step is not None:
                mj.mj_getState(m,d,state,flags)
                temp=step.with_suffix('.writing')
                with temp.open('wb')as file:np.savez(file,signature=signature,trace=a,state=state,history=history)
                temp.replace(step)
        if log is not None:print('t=%.4f body=%.6f x=%.5f angle=%.3f tau=%.5f shoulder=%.2f pairs=%.0f unload=%.0f'%(a[-1,0],a[-1,1],a[-1,2],math.degrees(a[-1,3]),a[-1,5],a[-1,7],a[-1,8],a[-1,60]),flush=True,file=log)
        acc.append(a);off+=count
        if count<len(sample)or (a[-1,1]<=0. and a[-1,1]-a[-1,2]<=0. and 'BENCH_KEEP_FREE'not in os.environ):break
    return np.vstack(acc)
def register(tag,hz,axis=False):
 if tag not in (['TE']if te else ['A','B','C']):raise ValueError(tag)
 mdl=root/'装配'/tag
 meta=read(mdl/'model_provenance.json')
 assert meta['target']==tag and meta['law']['config']==sha(root/'模型/spec.json')
 assert meta['thread']['out_sha']==sha(mdl/'finish/socket.bin')
 m=bench(mdl,axis);m.opt.timestep=1./hz
 d=mj.MjData(m)
 d.qpos[-2:]=[meta['half_mm'],D.start_angle()];d.qpos[0 if axis else 2]=-7.1
 return mdl,meta,m,d,build(mdl,axis,True)
def summarize(a,tag,T,hz):
    seat=np.flatnonzero(a[:,7]>0);idx=int(seat[0])if len(seat)else len(a)
    release=(a[:,0]>=T+.37)&(a[:,0]<=T+.60)
    rev=a[:,0]>=T+.77
    j=min(len(a)-1,round((T+.77)*hz)-1);f=a[j:,6]>0
    target=128 if tag in ('C','TE')else 0
    backward=np.degrees(a[j,3]-a[j:,3])
    peaks=[]
    if f.any():
        u=a[j:][:np.flatnonzero(f)[-1]+1]
        stop=abs(u[:,4])<.05*1.55
        ed=np.flatnonzero(np.diff(np.r_[False,stop,False])).reshape(-1,2)
        peaks=[float(backward[b])for b,e in ed if b>0 and e-b>=.010*hz and e<len(u)]
    result=dict(tag=tag,hz=hz,steps=len(a),duration_s=a[-1,0],angle_reference='reaction fixture; CW positive',first_touch_mm=a[np.flatnonzero(a[:,6]>0)[0],1]if np.any(a[:,6])else None,
       first_seat_s=a[idx,0]if idx<len(a)else None,first_seat_mm=a[idx,1]if idx<len(a)else None,
       preseat_peak_Nm=max(a[:idx,5]),through_seat_peak_Nm=max(a[:idx+1,5]),preload_peak_Nm=max(a[:,5]),unwind_peak_Nm=-min(a[rev,5])if np.any(rev)else None,
       min_hold_seat_N=min(a[release,7])if release.any()else None,min_hold_thread_N=min(a[release,6])if release.any()else None,
       min_hold_pairs=min(a[release,8])if release.any()else None,hold_peak_drive_Nm=max(abs(a[release,5]))if release.any()else None,
       max_pairs=max(a[:,8]),min_play_mm=min(a[:,2]),max_play_mm=max(a[:,2]),max_open_thrust_N=max(a[:,43]),max_residual_thrust_N=max(a[:,42]),
       max_friction_excess_N=max(a[:,44]),max_solve_error_N=max(a[:,29]),max_metal_residual_N=max(a[:,30]),
       max_lateral_mm=max(a[:,17]),max_tilt_deg=math.degrees(max(a[:,18])),final_depth_mm=a[-1,1],final_relative_mm=a[-1,2],final_thread_N=a[-1,6],final_pairs=a[-1,8],
       reached_stop=bool(len(seat)),withdrawn=bool(a[-1,1]<=0. and a[-1,1]-a[-1,2]<=0. and a[-1,6]==0. and a[-1,8]==0.),initial_holding_window_s=.23,
       in_motion_lowspeed_events=peaks,max_unloading_sites=max(a[:,60]),max_linearization_mm=max(a[:,70]),sum_positive_passivity_error_J=np.maximum(0.,a[:,76]).sum(),largest_energy_error_J=max(a[:,76]),max_back_load_N=max(a[:,64]),max_front_load_N=max(a[:,63]),hold_observed=bool(release.any() and a[-1,0]>=T+.6 and min(a[release,7])>0. and min(a[release,6])>0. and min(a[release,8])==target and max(abs(a[release,5]))==0))
    return result
def main(tag,hz,dest,limit=None,stop=None,axis=False):
    for k in ['J35_BEARING_LOG','BENCH_MAX_CLOSING_NM','BENCH_KEEP_FREE','J35_LOG','B4_M2_TRACE']:os.environ.pop(k,None)
    if limit is not None:
        assert limit>0;os.environ['BENCH_MAX_CLOSING_NM']=str(limit)
    mdl,meta,m,d,fn=register(tag,hz,axis)
    T,t,u=plan();end=t[-1]if stop is None else min(t[-1],stop)
    mid=(np.arange(round(end*hz))+.5)/hz
    cmd=np.column_stack([np.interp(mid,t,col) for col in u.T])
    dest.mkdir(parents=True,exist_ok=True)
    label=tag+'_'+str(hz)+('_limit'+str(limit)if limit else '')+('_axis'if axis else '')+('_short' if stop else '')
    pre=mj.get_mju_user_warning();messages=[];mj.set_mju_user_warning(lambda msg:messages.append(str(msg)))
    tic=time.monotonic()
    try:
        checkpoints=dest/('.'+label+'_中间状态')
        a=motion(mdl/'finish/socket.bin',m,d,fn,cmd,max(1,hz//4),sys.stdout,checkpoints=checkpoints)
    finally:mj.set_mju_user_warning(pre)
    if messages:raise ValueError(messages)
    assert np.array_equal(a[:,21],a[:,24]) and np.array_equal(a[:,21],a[:,25])
    q=summarize(a,tag,T,hz)
    q.update(model=meta['version'],model_source=sha(mdl/'model_provenance.json'),driver='3D'if not axis else 'guided',drive_limit_Nm=limit,
       warnings=messages,nominal_schedule_sha256=hashlib.sha256(u.tobytes()).hexdigest(),trajectory_sha256=hashlib.sha256(a.tobytes()).hexdigest(),
       ground_controller=False,source={str(x.relative_to(root)):sha(x)for x in [mdl/'physics/coupling.hpp',mdl/'finish/plant.hpp',mdl/'data/grasp.xml',mdl/'physics/mate_tables.hpp',mdl/'finish/socket.bin',Path(__file__).with_name('连续求解.cpp'),Path(__file__).with_name('装载连续.py'),Path(__file__)]})
    np.savez_compressed(dest/(label+'.npz'),waveform=u,trace=a,channels=names,start_s=T)
    indices=np.unique(np.r_[np.arange(0,len(a),max(1,hz//100)),len(a)-1,np.argmax(a[:,5]),np.argmin(a[:,5]),np.argmax(a[:,7]>0.)])
    with (dest/(label+'.csv')).open('w',encoding='utf-8-sig',newline='')as h:
        w=csv.writer(h);w.writerow(names);w.writerows(a[indices])
    (dest/(label+'.json')).write_text(json.dumps(q,ensure_ascii=False,indent=2,allow_nan=False,default=float)+'\n')
    if checkpoints.exists() and not os.getenv('S5_RETAIN_CHECKPOINTS'):
        for part in checkpoints.glob('chunk_*.npz'):part.unlink()
        if not any(checkpoints.iterdir()):checkpoints.rmdir()
    print('saved',label,round(time.monotonic()-tic,3),'seconds',q['hold_observed'],q['withdrawn'],flush=True)
if __name__=='__main__':
 if not __debug__:raise RuntimeError('Checks require Python without -O')
 p=argparse.ArgumentParser();p.add_argument('tag',choices=['TE']if te else list('ABC'));p.add_argument('--hz',type=int,default=7680)
 p.add_argument('--dest',type=Path,required=True);p.add_argument('--limit',type=float);p.add_argument('--stop',type=float);p.add_argument('--axis',action='store_true')
 z=p.parse_args();main(z.tag,z.hz,z.dest,z.limit,z.stop,z.axis)
