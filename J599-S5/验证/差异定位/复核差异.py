"""离线投影与同轴控制变量试验。只读三维原始记录，不推进三维状态。"""
from pathlib import Path
import argparse
import csv
import ctypes as ct
import hashlib
import json
import math
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
import zipfile
import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
OLD = HERE/'无微滑记忆'
DEG = 180/math.pi
KNOT = 5.254
HOLD = (4.854,5.084)
BASE = 'da5de85027b644d68f1fd5d4c0c7849de89da3139ec0c4cc031373670e551216'


def read(p):
    return json.loads(p.read_text(encoding='utf-8'))


def file_sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def array_sha(a):
    return hashlib.sha256(a.data).hexdigest()


def dump(p,rows):
    assert rows
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        cols = list(dict.fromkeys(k for r in rows for k in r))
        w = csv.DictWriter(f,fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k:(format(v,'.12g') if isinstance(v,(float,np.floating)) else v)
                        for k,v in r.items()})


def load3(code,hz=7680,cap=False,folder=OLD):
    p = folder/('限扭' if cap else '三维')/(code+('_150' if cap else f'_{hz}'))
    info = read(p.with_suffix('.json'))
    with np.load(p.with_suffix('.npz'),allow_pickle=False) as a:
        z = a['trace']
        names = a['channels']
        assert names[0]=='time_s' and names[1]=='core_mm' and names[51]=='shield_axial_N'
        assert names[92]=='resolved_clip_radial_N' and names[95]=='face_axial_N'
        u = None if cap else a['waveform']
    assert array_sha(z)==info['trace_sha' if cap else 'trajectory_sha256']
    if cap:
        assert info['initial_sha']==file_sha(folder/'限扭'/f'{code}_4秒.npz')
    else:
        assert array_sha(u)==info['nominal_schedule_sha256']==BASE
    return z,u,info


def kinematics(d,hz):
    """邻接步末位姿重建刚体速度。第 i 行受力点在积分前姿态上构造。"""
    xyz = np.c_[d[:,77:79],-d[:,1]]
    q = Rotation.from_quat(d[:,[80,81,82,79]])
    omega = (q[1:]*q[:-1].inv()).as_rotvec()*hz
    vel = np.diff(xyz,axis=0)*hz
    assert np.max(abs(vel[:,2]-d[1:,57]))<1.e-7
    y = np.c_[xyz[:-1],q[:-1].as_matrix().reshape(-1,9),vel,omega]
    return np.vstack([y[0],y])


def make_projector(root,k,work,header):
    """仅编译姿态到接触点的几何与压力表查询。未调用三维动力学。"""
    import mujoco
    sdk = Path(mujoco.__file__).parent
    fields = root/'装配'/k
    libpath = work/f'{k}.so'
    subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC','-Wl,-Bsymbolic','-fno-gnu-unique',
        '-ffp-contract=off',str(HERE/'接触投影.cpp'),'-I'+str(OLD/'方程'),
        '-I'+str(header),'-I'+str(fields/'physics'),'-I'+str(fields/'finish'),'-I'+str(sdk/'include'),
        str(sdk/'libmujoco.so.3.3.7'),'-Wl,-rpath,'+str(sdk),'-o',str(libpath)],check=True)
    lib = ct.CDLL(str(libpath))
    V = ct.c_void_p
    lib.project.argtypes=[ct.c_int,V,V,ct.c_double,ct.c_char_p]
    lib.project.restype=ct.c_int
    def project(y,hz):
        assert y.shape[1]==18
        x = np.ascontiguousarray(y,dtype='f8')
        out = np.zeros((len(y),24))
        err = ct.create_string_buffer(512)
        rc = lib.project(len(y),x.ctypes.data,out.ctypes.data,hz,err)
        if rc:
            raise ValueError(err.value)
        assert np.isfinite(out).all()
        return out
    return project


def actuator(d,u,hz,limit=None):
    # The free-body bench samples spring position and velocity BEFORE the step.
    mid = d[1:,0]-.5/hz
    driver = np.column_stack([np.interp(mid,np.arange(len(u))*.001,col) for col in u.T])
    tau = (driver[:,2]+driver[:,3]*(driver[:,4]-d[:-1,3])-driver[:,5]*d[:-1,4])*.001
    if limit is not None:
        tau = np.minimum(tau,limit)
    return np.max(abs(tau-d[1:,5]))


def old_projection(code,d,hz,ids,y,project,where):
    ans = []
    motion = y[ids].copy()
    p = project(motion,hz)
    # Reproject the same contact locations after replacing only the
    # non-axial velocity by an average over adjacent steps.
    span = max(1,round(hz*.002))
    cs = np.vstack([np.zeros(6),np.cumsum(y[:,12:],axis=0)])
    motion[:,12:] = (cs[ids+1]-cs[ids+1-span])/span
    motion[:,14] = y[ids,14]
    smooth = project(motion,hz)
    for j,col,fr,label in [(0,51,90,'屏蔽簧'),(12,49,92,'插孔夹簧')]:
        if j==12 and code!='C':
            continue
        q = p[:,j:j+12]
        load = d[ids,col]
        vel = y[ids,12:]
        delta = q[:,2]-load
        assert np.max(abs(q[:,0]-d[ids,fr]))<.025
        assert np.mean(abs(delta))<.04
        # All velocities in the common metal shoulder approach are well away
        # from the pin nose or the EMI entry ramp.
        row = dict(case=code,hz=hz,region=where,source=label,n=len(ids),
            radial_mean_N=np.mean(d[ids,fr]),measured_N=load.mean(),reconstructed_N=q[:,2].mean(),
            projection_mean_abs_error_N=np.mean(abs(delta)),projection_max_abs_error_N=max(abs(delta)),
            radial_max_abs_error_N=max(abs(q[:,0]-d[ids,fr])),axial_velocity_only_N=q[:,3].mean(),
            translation_only_N=q[:,4].mean(),axial_plus_spin_N=q[:,5].mean(),
            translation_and_yaw_N=q[:,6].mean(),smoothed_transverse_N=smooth[:,j+2].mean(),
            projected_work_mJ=-np.sum(load*vel[:,2])/hz,local_shear_work_loss_mJ=np.sum(q[:,9])/hz,
            regularized_load_fraction=q[:,10].sum()/q[:,11].sum(),
            mean_insertion_speed_mm_s=-np.mean(vel[:,2]),
            mean_abs_local_axial_mm_s=q[:,8].sum()/q[:,11].sum(),
            mean_local_tangential_mm_s=q[:,7].sum()/q[:,11].sum(),
            lateral_rms_mm_s=np.sqrt(np.mean(np.sum(vel[:,:2]**2,axis=1))),
            tilt_rate_rms_rad_s=np.sqrt(np.mean(np.sum(vel[:,3:5]**2,axis=1))),
            lateral_x_lag1=np.corrcoef(vel[:-1,0],vel[1:,0])[0,1],
            x_sign_flip_fraction=np.mean(vel[:-1,0]*vel[1:,0]<0.),
            peak_tilt_deg=max(d[ids,18])*DEG,
            peak_offset_mm=max(d[ids,17]))
        ans.append(row)
    return ans


def profile3(d,ids):
    v = d[ids]
    return dict(samples=len(ids),mean_D_mm=np.mean(v[:,1]),drive_Nm=np.mean(v[:,5]),
        thread_Nm=-np.mean(v[:,46]),front_Nm=-np.mean(v[:,47]),cam_Nm=-np.mean(v[:,48]),
        mean_speed_rad_s=np.mean(v[:,4]),thrust_N=np.mean(v[:,63]),seal_N=np.mean(v[:,50]),
        shield_N=np.mean(v[:,51]),pin_N=np.mean(v[:,49]),bore_N=np.mean(v[:,52]),
        peripheral_N=np.mean(v[:,94]),lip_N=np.mean(v[:,95]),
        ideal_axial_shield_N=.18*np.mean(v[:,90]),ideal_axial_pin_N=.25*np.mean(v[:,92]))


def profile1(z,ids):
    v = z[ids]
    return dict(samples=len(ids),mean_D_mm=v.D.mean(),drive_Nm=v.drive.mean()*.001,
        thread_Nm=-v.moment_thread.mean()*.001,front_Nm=-v.moment_front.mean()*.001,
        cam_Nm=-v.moment_back.mean()*.001,mean_speed_rad_s=v.omega.mean(),thrust_N=v.front_axial_N.mean(),
        seal_N=(v.lip+v.seal).mean(),shield_N=(v.shield_ramp+v.shield_drag).mean(),
        pin_N=v.pin_axial.mean(),bore_N=0.,peripheral_N=v.seal.mean(),lip_N=v.lip.mean(),
        ideal_axial_shield_N=v.shield_muN.mean(),ideal_axial_pin_N=.25*v.pin_normal.mean())


def indices(d,seat,lower,upper):
    return np.flatnonzero((np.arange(len(d))<seat)&(d>=lower)&(d<upper))


def comparisons(code,d,r,hz):
    rows = []
    i3 = int(np.flatnonzero(d[:,7]>0.)[0])
    i1 = int(np.flatnonzero(r.normal_seat>0.)[0])
    edges = [(14.95,15.0114)]+[(14.95+j*.01,14.96+j*.01) for j in range(6)]
    for lo,hi in edges:
        p = profile1(r,indices(r.D,i1,lo,hi))
        q = profile3(d,indices(d[:,1],i3,lo,hi))
        lever = 1000*(q['thread_Nm']+q['front_Nm'])/q['thrust_N']
        pair = (p['shield_N']+p['pin_N'])-(q['shield_N']+q['pin_N'])
        change = p['drive_Nm']-q['drive_Nm']
        eq = pair*lever*.001
        row = dict(case=code,hz=hz,from_mm=lo,to_mm=hi,delta_coax_minus_3d_Nm=change,
            effective_arm_mm=lever,shield_and_pin_delta_N=pair,
            equivalent_torque_Nm=eq,remaining_gap_Nm=change-eq,
            replacing_only_axial_friction_Nm=q['drive_Nm']+eq)
        for prefix,values in [('coax',p),('free',q)]:
            row.update({prefix+'_'+key:v for key,v in values.items()})
        rows.append(row)
    return rows


def works(code,d,r,hz):
    """等深度和等螺母相对角的有符号分量功。保留完整转角与轴移的符号。"""
    j = np.flatnonzero(d[:,0]>=KNOT)[0]
    k = np.flatnonzero(r.t>=KNOT)[0]
    full3 = indices(d[:,1],np.flatnonzero(d[:,7]>0.)[0],14.95,15.0114)
    full1 = indices(r.D,np.flatnonzero(r.normal_seat>0.)[0],14.95,15.0114)
    windows = [('抵肩前',full3,full1)]
    if code=='A':
        a = DEG*(d[j-1,20]-d[:,20])
        b = DEG*(r.theta[k-1]-r.theta)
        for n in range(3):
            lo,hi = 100.+90*n,130.+90*n
            windows.append((f'相对角{lo:g}至{hi:g}度',
                np.flatnonzero((d[:,0]>=KNOT)&(a>=lo)&(a<hi)),
                np.flatnonzero((r.t>=KNOT)&(b>=lo)&(b<hi))))
    def line(region,tag,ids,D,angle,spin,drive,thread,thrust,shield,pin,seal):
        def delta(y):
            return y[ids]-y[ids-1]
        step = delta(D)
        body = delta(angle)
        relative = delta(spin)
        return dict(case=code,region=region,model=tag,net_D_mm=step.sum(),
            angle_deg=DEG*body.sum(),relative_deg=DEG*relative.sum(),
            drive_rot_mJ=1000*np.sum(drive[ids]*body),
            thread_rot_mJ=1000*np.sum(thread[ids]*body),
            bearing_relative_rot_mJ=1000*np.sum(thrust[ids]*relative),
            shield_on_body_axis_mJ=-np.sum(shield[ids]*step),
            pins_on_body_axis_mJ=-np.sum(pin[ids]*step),seal_on_body_axis_mJ=-np.sum(seal[ids]*step))
    rows = []
    for label,i3,i1 in windows:
        rows.append(line(label,'同轴',i1,r.D,r.theta,r.theta,r.drive*.001,
            r.moment_thread*.001,(r.moment_front+r.moment_back)*.001,r.shield_drag+r.shield_ramp,
            r.pin_axial,r.seal+r.lip))
        rows.append(line(label,'三维无记忆',i3,d[:,1],d[:,3],d[:,20],d[:,5],d[:,46],
            d[:,47]+d[:,48],d[:,51],d[:,49],d[:,50]))
    return rows


def cap_compare(code,d,r,case_name):
    """在各自 4 s 检查点施加相同的限幅数值。保持窗排除重新接入外驱的时段。"""
    mask = (d[:,0]>=HOLD[0])&(d[:,0]<=HOLD[1])
    held = (r.t>HOLD[0]+1.e-10)&(r.t<=HOLD[1]+1.e-10)
    def report(label,clock,D,tau,stop,front,shield,pin,seal,hold):
        seat = np.flatnonzero(stop>0.)
        assert np.max(tau)<=1.5+1.e-9 and np.max(abs(tau[hold]))==0.
        return dict(case=code,model=label,cap_Nm=1.5,
            max_D_mm=np.max(D),peak_drive_Nm=np.max(tau),
            first_seat_s=None if not len(seat) else clock[seat[0]],
            hold_min_D_mm=min(D[hold]),hold_min_seat_N=np.min(stop[hold]),
            hold_mean_seat_N=np.mean(stop[hold]),hold_mean_front_N=np.mean(front[hold]),
            hold_seal_N=np.mean(seal[hold]),hold_shield_N=np.mean(shield[hold]),hold_pin_N=np.mean(pin[hold]))
    return [report('同轴',r.t,r.D,r.drive*.001,r.normal_seat,r.normal_front,r.shield_drag,r.pin_axial,
                   r.lip+r.seal,held),
            report(case_name,d[:,0],d[:,1],d[:,5],d[:,7],d[:,63],d[:,51],d[:,49],d[:,50],mask)]


def windows(mask):
    return np.flatnonzero(np.diff(np.r_[False,mask,False])).reshape(-1,2)


def guide_estimate(header,code,d,y,hz):
    """旧轨迹未单独导出导向轴向分量。用本体质心平动平衡估计剩余项。"""
    shape = ET.parse(header/'grasp.xml')
    m = shape.find('.//body[@name="instrumented_tool"]/inertial')
    mass = float(m.get('mass'))
    center = np.fromstring(m.get('pos'),sep=' ')
    arm = y[:,3:12].reshape(-1,3,3)@center
    v = y[:,14]+np.cross(y[:,15:],arm)[:,2]
    inertia = np.diff(v,prepend=v[0])*mass*hz*.001
    # Positive residual resists withdrawal. Force direction is projected on
    # socket Z. An unreported off-axis joint component remains in the balance.
    residual = d[:,64]-d[:,63]+d[:,49:53].sum(axis=1)-mass*9.81-inertia
    return residual,inertia


def event_rows(d,hz,mask,tag,angle,cam,torque,omega,clock,rel=None):
    rows = []
    start,end = np.flatnonzero(mask)[[0,-1]]
    for a,b in windows(mask & (abs(omega)<.05*1.55)):
        if a==start or b>=end+1 or (b-a)*1000<hz:
            continue
        m = cam[a:b].max()
        rows.append(dict(model=tag,hz=hz,start_s=clock[a]-1./hz,from_deg=angle[a],
            relative_deg=angle[a] if rel is None else rel[a],
            duration_ms=1000*(b-a)/hz,minimum_ms_met=bool(1000*(b-a)>=10*hz),
            peak_cam_N=m,loaded=bool(m>1.e-5),peak_drive_Nm=max(torque[a:b])))
    return rows


def reloading(tag,hz,t,mask,angle,speed,D,cam,thread,back,shield,drive):
    """越坡后先找平台，再找重新冒出的牙力。10 N 仅为观测载荷建立速度。"""
    ids = np.flatnonzero(mask & (cam>1.e-5))
    gaps = np.flatnonzero(np.diff(ids)>.04*hz)+1
    clusters = np.split(ids,gaps)
    rows = []
    for n,ix in enumerate(clusters):
        end = ix[-1]
        next_a = clusters[n+1][0] if n+1<len(clusters) else np.flatnonzero(mask)[-1]
        platform = np.flatnonzero(back[end+1:next_a]>1.e-4)
        if not platform.size:
            continue
        platform = end+1+platform[0]
        release = np.flatnonzero(thread[platform:next_a]<1.e-5)
        if not release.size:
            continue
        loose = platform+release[0]
        joined = np.flatnonzero(thread[loose:next_a]>1.e-4)
        if not joined.size:
            continue
        j = loose+joined[0]
        point = min(next_a,j+round(.060*hz))
        w = np.flatnonzero(shield[j:point]>=10.)
        k = None if not len(w) else j+w[0]
        z = windows(abs(speed[j:point])<.05*1.55)
        longest = max((b-a for a,b in z),default=0)*1000/hz
        rows.append(dict(model=tag,hz=hz,index=n+1,entry_deg=angle[ix[0]],slope_exit_deg=angle[end],
            first_pad_deg=angle[platform],thread_returns_deg=angle[j],thread_return_s=t[j],
            D_at_return_mm=D[j],shield_at_return_N=shield[j],to_10N_ms=None if k is None else (k-j)*1000/hz,
            retreat_to_10N_mm=None if k is None else D[j]-D[k],min_abs_omega_rad_s=np.min(abs(speed[j:point])),
            max_dwell_after_reload_ms=longest,peak_drive_after_reload_Nm=np.max(drive[j:point])))
    return rows


def ramp_rows(header,d,hz,y,tag):
    t,angle,omega,cam = d[:,0],d[:,3],d[:,4],d[:,11]
    j = np.flatnonzero(t>=KNOT)[0]
    last = np.flatnonzero(d[:,6]>0.)[-1]
    a = DEG*(angle[j-1]-angle)
    rel = DEG*(d[j-1,20]-d[:,20])
    m = (np.arange(len(d))>=j)&(np.arange(len(d))<=last)
    events = event_rows(d,hz,m,tag,a,cam,-d[:,5],omega,t,rel)
    regrip = reloading(tag,hz,t,m,a,omega,d[:,1],cam,d[:,6],d[:,64],-d[:,51],-d[:,5])
    extra,inertia = guide_estimate(header,'A',d,y,hz)
    rows = []
    for e in events:
        if not (e['minimum_ms_met'] and e['loaded']):
            continue
        begin = np.searchsorted(t,e['start_s']+.5/hz)
        end = begin + round(hz*e['duration_ms']*.001)
        count = max(1,round(.0015*hz))
        region = slice(end-count,end)
        v = d[region]
        row = dict(model=tag,hz=hz,angle_deg=e['from_deg'],relative_angle_deg=e['relative_deg'],
            near_ms=e['duration_ms'],tail_ms=count*1000/hz,mean_drive_Nm=-np.mean(v[:,5]),
            thread_Nm=np.mean(v[:,46]),rear_Nm=np.mean(v[:,47]+v[:,48]),
            pull_N=np.mean(v[:,64]),shield_N=-np.mean(v[:,51]),
            guide_normal_N=np.mean(v[:,19]),guide_friction_scale_N=.32*np.mean(v[:,19]),
            core_inertia_N=np.mean(inertia[region]),remaining_load_N=np.mean(extra[region]),
            tilt_max_deg=np.max(v[:,18])*DEG,pressure_error_N=np.max(v[:,29]))
        # Quasi-static budget only, not a replacement load in either trajectory.
        # Total effective arm ≈ 4.04 mm for the working thread + 9.42 mm on the bevel.
        row['torque_equivalent_Nm'] = row['remaining_load_N']*.01346
        row['delay_scale_ms'] = row['torque_equivalent_Nm']*1000/(3.5*1.55)
        rows.append(row)
    return events,regrip,rows


def local_axial(model):
    """Only the EMI tangent stiffness changes between these independent trials."""
    sys.path.insert(0,str(model))
    from j599 import dynamics as D
    t,u = D.reference()
    assert array_sha(u)==BASE
    events,reload,summary = [],[],[]
    hz = 128000
    for k in (350.,3500.,35000.,350000.):
        cfg = D.Setup.for_build('A',k_shield=k)
        y,w = D.run(u,cfg,substeps=hz//1000,native=True)
        j = round(KNOT*hz)
        n = np.arange(len(w))
        last = np.flatnonzero(w.thread>0.)[-1]
        angle = DEG*(w.theta[j-1]-w.theta)
        m = (n>=j)&(n<=last)
        tag = f'同轴 K={k:g}'
        q = event_rows(None,hz,m,tag,angle,w.cam,-w.drive*.001,w.omega,(n+1)/hz)
        events.extend(q)
        # Use the native 1 ms records for an independently observable estimate
        # of force recovery, since the high-rate stream omits the EMI force.
        m = (y.t>KNOT)&(y.t<=(last+1)/hz)
        reload.extend(reloading(tag,1000,y.t,m,DEG*(w.theta[j-1]-y.theta),y.omega,
            y.D,y.normal_cam,y.normal_thread,y.back_axial_N,-y.shield_drag-y.shield_ramp,-y.drive*.001))
        cylinder = (y.D>13.5)&(y.D<14.)
        summary.append(dict(k_shield_N_mm=k,hz=hz,reference_hash=BASE,native_sha256=array_sha(w),
            displacement_to_limit_um=1000*np.mean(y.shield_muN[cylinder])/k,
            count=sum(r['minimum_ms_met'] for r in q),
            on_ramp=sum(r['minimum_ms_met'] and r['loaded'] for r in q),
            other=sum(r['minimum_ms_met'] and not r['loaded'] for r in q),
            first_hold_N=np.min(y.min_seat_N[(y.t>4.854)&(y.t<=5.084)]),
            max_positive_friction_error_mJ=max(y.shear_max_created_mJ)))
        del w
    return events,reload,summary


def run(root,dest,model):
    dest.mkdir(parents=True,exist_ok=True)
    forces,limits,projections,brackets,stats,activation = [],[],[],[],[],[]
    work_rows = []
    events,reload,controls = local_axial(model)
    assert controls[0]['native_sha256']==read(root/'验证/同轴/A_同轴.json')['native_sha256']
    with tempfile.TemporaryDirectory(prefix='J599_compare_') as work:
        for code in 'ABC':
            header = Path(work)/code
            header.mkdir()
            with zipfile.ZipFile(OLD/'方程/插芯输入.zip') as pack:
                for name in ('mate_tables.hpp','points.hpp','geometry_data.hpp','grasp.xml'):
                    (header/name).write_bytes(pack.read(code+'/'+name))
            projector = make_projector(root,code,Path(work),header)
            with np.load(root/'验证/同轴'/f'{code}_同轴.npz',allow_pickle=False) as packet:
                r = packet['trace'].view(np.recarray)
                ref = packet['waveform']
            with np.load(root/'验证/同轴/末段'/f'{code}_分支.npz',allow_pickle=False) as packet:
                c = packet['限矩1.500'].view(np.recarray)
            for hz in ((3840,7680) if code=='A' else (7680,)):
                d,u,meta = load3(code,hz)
                assert np.array_equal(ref,u)
                for name in ('plant.hpp','coupling.hpp','连续求解.cpp'):
                    old_hash = next(v for k,v in meta['source'].items() if k.endswith('/'+name))
                    assert old_hash==file_sha(OLD/'方程'/name)
                for name in ('mate_tables.hpp','grasp.xml'):
                    key = next(k for k in meta['source'] if k.endswith('/'+name))
                    assert meta['source'][key]==file_sha(header/name)
                if hz==3840:
                    stats.append(dict(case=code,hz=hz,schedule_hash=array_sha(u),
                        trace_hash=array_sha(d),max_pressure_iterations=int(max(d[:,28])),
                        max_pressure_miss_N=max(d[:,29]),included_in_mechanics=False))
                    continue
                y = kinematics(d,hz)
                tag = f'三维无记忆 {hz}'
                forces.extend(comparisons(code,d,r,hz))
                work_rows.extend(works(code,d,r,hz))
                seat = np.flatnonzero(d[:,7]>0.)[0]
                io = indices(d[:,1],seat,14.95,15.0114)
                projections.extend(old_projection(code,d,hz,io,y,projector,'抵肩前'))
                st = dict(case=code,hz=hz,schedule_hash=array_sha(u),included_in_mechanics=True,
                    trace_hash=array_sha(d),max_pressure_iterations=int(max(d[:,28])),
                    max_pressure_miss_N=max(d[:,29]),
                    max_input_reconstruction_error_Nm=actuator(d,u,hz),
                    peak_preseat_Nm=max(d[:seat,5]),first_seat_s=d[seat,0])
                if code=='A':
                    q,k,h = ramp_rows(header,d,hz,y,tag)
                    events.extend(q)
                    reload.extend(k)
                    brackets.extend(h)
                if hz==7680:
                    # The old on-disk body/EMI law had an iteration cap of 64.
                    # No step reached the continuation branch at this rate.
                    assert max(d[:,28])<=64
                    limited,_,cap = load3(code,cap=True)
                    limits.extend(cap_compare(code,limited,c,tag))
                    ref3 = d[4*hz:4*hz+len(limited)]
                    active = int(np.flatnonzero(np.any(ref3!=limited,axis=1))[0])
                    first3 = int(np.flatnonzero(limited[:,7]>0.)[0])
                    first1 = int(np.flatnonzero(c.peak_drive>=1500.-1.e-9)[0])
                    assert ref3[active,5]>1.5 and limited[active,5]==1.5
                    activation.append(dict(case=code,coax_first_limited_ms_end_s=c.t[first1],
                        coax_D_at_that_ms_mm=c.D[first1],first_limited_3d_s=limited[active,0],
                        D_first_limited_3d_mm=limited[active,1],preseat_peak_free_Nm=max(ref3[:first3,5]),
                        seat_step_3d_s=limited[first3,0],D_first_seat_3d_mm=limited[first3,1],
                        limit_to_seat_ms=(first3-active)*1000./hz,
                        limit_to_seat_um=(limited[first3,1]-limited[active,1])*1000.,
                        clipped_steps_before_seat=int(np.sum(limited[:first3,5]==1.5))))
                    capcheck = actuator(limited,u,hz,1.5)
                    st.update(max_cap_reconstruction_error_Nm=capcheck,
                              cap_hash=array_sha(limited),max_limited_iterations=int(max(limited[:,28])))
                    assert capcheck<1.e-7
                assert st['max_input_reconstruction_error_Nm']<1.e-7
                stats.append(st)
    dump(dest/'分量功.csv',work_rows)
    dump(dest/'原轨迹与驱动.csv',stats)
    dump(dest/'同深度传矩.csv',forces)
    dump(dest/'姿态与摩擦投影.csv',projections)
    dump(dest/'限扭与保持.csv',limits)
    dump(dest/'首次限幅与接触.csv',activation)
    dump(dest/'近停逐条.csv',events)
    dump(dest/'重新承载.csv',reload)
    dump(dest/'斜坡尾部力平衡.csv',brackets)
    dump(dest/'单因素微滑.csv',controls)
    print('完成姿态与接触投影，另复算同轴四个切向刚度档。')


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=HERE.parents[1])
    ap.add_argument('--dest',type=Path,default=HERE)
    ap.add_argument('--coaxial-model',type=Path)
    options = ap.parse_args()
    if not __debug__:
        raise RuntimeError('请勿关闭断言')
    run(options.root,options.dest,options.coaxial_model or options.root/'模型')
