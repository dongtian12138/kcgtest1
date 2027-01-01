"""台架共用的加载、存档、原生采样分析和一致性校验。"""
from pathlib import Path
import copy
import csv
import hashlib
import json
import math
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT / '模型'))
from j599 import dynamics as D
from j599.ratchet import lift, slope_arm

S4_INPUT = 'da5de85027b644d68f1fd5d4c0c7849de89da3139ec0c4cc031373670e551216'
DEFAULT = ROOT / '验证' / '同轴'
RATE, TURN, END_TURN, REVERSE = 1.55, .190, 4.674, 5.254
HOLD_START, HOLD_END = 4.854, 5.084
DEG = 180 / math.pi


def sha(data):
    if isinstance(data,Path):
        data = data.read_bytes()
    return hashlib.sha256(data).hexdigest()


def put(path,data):
    path.parent.mkdir(exist_ok=True,parents=True)
    path.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False,
                               default=lambda x:x.item())+'\n',encoding='utf-8')


def csv_write(path,rows):
    rows = list(rows)
    if not rows:
        raise ValueError(f'empty table {path.name}')
    path.parent.mkdir(exist_ok=True,parents=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w',encoding='utf-8-sig',newline='') as file:
        writer = csv.DictWriter(file,fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k:format(v,'.12g') if isinstance(v,(float,np.floating))
                             else v for k,v in row.items()})


def snap(rig):
    """不含调用者可选夹具开关。相同哈希意味着坐标、速度及接触历史均相同。"""
    return np.r_[rig.t,rig.q,rig.v,rig.memory]


def cadence(hz):
    if hz%1000 or hz<1000:
        raise ValueError('以 1 ms 为记录周期，积分频率须是 1000 Hz 的整数倍')
    return hz//1000


def zeros(ms):
    return np.zeros((ms+1,7))


def earlier():
    t,u = D.reference()
    if sha(u)!=S4_INPUT:
        raise ValueError('reference driver differs from S4')
    return t,u


def check(y):
    """数值检查独立于任何卡顿门限。能量账仅针对动力学与接触储能。"""
    if len(y)==0:
        raise ValueError('empty trace')
    assert max(abs(y.D-y.S-y.setback))<1.e-10
    assert max(abs(y.v-y.v_S-y.v_gap))<1.e-9
    assert min(y.min_mu_margin_N)>-1.e-9
    assert max(y.balance_residual_N)<1.e-7 and max(y.balance_residual_Nmm)<1.e-6
    assert max(y.rear_max_created_mJ)<1.e-8
    assert max(y.max_created_mJ)<1.e-8
    assert max(y.shear_max_created_mJ)<1.e-8
    assert max(y.normal_max_created_mJ)<1.e-8
    assert np.max(abs(y.normal_loss_mJ+y.shear_loss_mJ-y.contact_loss_mJ))<1.e-8
    assert sum(y.energy_error_mJ)<1.e-4
    for name in ('front','back','cam','thread','seat'):
        assert min(y['normal_'+name])>=0.
    return dict(balance_force_N=max(y.balance_residual_N),
                balance_moment_Nmm=max(y.balance_residual_Nmm),
                minimum_cone_margin_N=min(y.min_mu_margin_N),
                substep_positive_contact_error_mJ=max(y.max_created_mJ),
                substep_positive_back_error_mJ=max(y.rear_max_created_mJ),
                sum_abs_balance_error_mJ=sum(y.energy_error_mJ),
                normal_loss_mJ=sum(y.normal_loss_mJ),shear_loss_mJ=sum(y.shear_loss_mJ),
                substep_positive_normal_error_mJ=max(y.normal_max_created_mJ),
                substep_positive_shear_error_mJ=max(y.shear_max_created_mJ),
                contact_work_mJ=sum(y.contact_work_mJ),contact_loss_mJ=sum(y.contact_loss_mJ),
                final_contact_storage_mJ=y.contact_U_mJ[-1],
                rear_work_mJ=sum(y.rear_work_mJ),rear_loss_mJ=sum(y.rear_loss_mJ),
                final_rear_storage_mJ=y.rear_U_mJ[-1],
                input_mJ=sum(y.input_work),gravity_mJ=sum(y.gravity_work_mJ),
                signed_material_table_work_mJ=sum(y.table_work_mJ),
                implicit_inertial_loss_mJ=sum(y.inertial_loss_mJ),
                final_kinetic_mJ=y.kinetic_mJ[-1],splits=round(sum(y.splits)),
                max_bisection_depth=round(max(y.split_depth)),max_iterations=round(max(y.iterations)))


def sweep(x,y):
    """S4 同款平滑弹性手柄轨迹，端点速度为零。只指定手柄角，不指定螺母角。"""
    duration = abs((y-x)*DEG)/45+.25
    t = np.arange(round((duration+.2)*1000)+1)*.001
    s = np.clip(t/duration,0,1)
    a = np.tile([0.,0.,0.,3500.,x,30.,.075],(len(t),1))
    a[:,4] = x+(y-x)*(s-np.sin(2*np.pi*s)/(2*np.pi))
    return a


def ungrip(anchor):
    a = zeros(350)
    w = .5+.5*np.cos(np.pi*np.clip(np.arange(len(a))/120.,0.,1.))
    a[:,3],a[:,4],a[:,5],a[:,6] = 3500.*w,anchor,30.*w,.075*w
    return a


def prepare(cfg,hz,at_200):
    """原波形进入，再以静态手柄终点校准准备姿态。正式试验不使用姿态校正。"""
    _,u = earlier()
    stage = 2150 if at_200 else 2650
    rig = D.Rig(cfg,substeps=cadence(hz))
    z = rig.advance(u[:stage+1])
    origin = z.theta[np.flatnonzero(z.normal_thread>0.)[0]]
    target = origin+(math.radians(200.) if at_200 else math.tau-(D.S['shoulder']-12.5)/D.h)
    anchor = target
    for _ in range(10):
        other = copy.deepcopy(rig)
        approach = sweep(u[stage,4],anchor)
        y = other.advance(approach)
        err = target-y.theta[-1]
        if abs(DEG*err)<.002:
            break
        anchor += err
    else:
        raise RuntimeError('fixture could not prepare the angular starting point')
    release = ungrip(anchor)
    stop = other.advance(release)
    for part in (z,y,stop):
        check(part)
    info = dict(origin_deg=origin*DEG,actual_deg=(other.q[2]-origin)*DEG,
                D_mm=other.q[0],x_mm=other.q[1],S_mm=other.q[0]-other.q[1],
                front_N=stop.normal_front[-1],thread_N=stop.normal_thread[-1],
                emi_drag_N=stop.shield_drag[-1],pin_drag_N=stop.pin_friction[-1],
                preparatory_anchor_rad=anchor,reference_ms=stage,
                state_hash=sha(snap(other)),state=snap(other).tolist(),
                prepared_input_hash=sha(np.vstack([u[:stage+1],approach,release])))
    return other,info


def intervals(mask):
    return np.flatnonzero(np.diff(np.r_[np.int8(0),mask,np.int8(0)])).reshape(-1,2)


def first(mask,default=None):
    ids = np.flatnonzero(mask)
    return int(ids[0]) if len(ids) else default


def events(w,hz,start,end,sign,rate=RATE,free=None):
    """沿用 S3 原生采样口径，不按预测相位筛选。另标记实际受载支路。"""
    if free is None:
        free = end
    origin = w.theta[start-1]
    angle = lambda i: sign*(w.theta[i]-origin)*DEG
    def kind(a,b):
        if a==start:
            return '起动'
        if b==end:
            return '终段'
        return '脱牙后' if a>=free else '行程中'
    scores,records = [],[]
    for fraction in (.025,.05,.10):
        ids = intervals(abs(w.omega[start:end])<rate*fraction)+start
        for ms in (5,10,15):
            filtered = [(a,b) for a,b in ids if 1000*(b-a)>=ms*hz and kind(a,b)=='行程中']
            scores.append(dict(fraction=fraction,ms=ms,n=len(filtered),
                               ramp=sum(int(w.cam[a:b].max()>0.) for a,b in filtered)))
        if fraction!=.05:
            continue
        for a,b in ids:
            if 1000*(b-a)<hz:
                continue
            x = w[a:b]
            ramp = x.cam.max()>0.
            cause = ('斜坡承载' if ramp else '抵肩' if x.seat.max()>0. else
                     '胶唇参与' if np.any(x.lip) else '后平面' if x.back.max()>0.
                     else '前平面' if x.front.max()>0. else '牙面' if x.thread.max()>0. else '自由')
            records.append(dict(kind=kind(a,b),surface=cause,start_s=a/hz,end_s=b/hz,
                                duration_ms=1000*(b-a)/hz,deg=angle(a),deg_end=angle(b-1),
                                peak_Nm=np.max(sign*x.drive)*.001,peak_back_Nm=np.max(abs(x.moment_back))*.001,
                                peak_cam_N=x.cam.max(),peak_back_N=x.back.max(),peak_thread_N=x.thread.max(),
                                D_mm=x.D[0],x_mm=x.D[0]-x.S[0]))
    active = [r for r in records if r['kind']=='行程中' and r['duration_ms']>=10]
    angles = [a['deg'] for a in active]
    prior = w[start-1]
    last = w[end-1]
    return dict(delta_D_mm=last.D-prior.D,delta_S_mm=last.S-prior.S,
                delta_x_mm=(last.D-last.S)-(prior.D-prior.S),
                n=len(active),n_on_ramp=sum(int(a['peak_cam_N']>0) for a in active),
                non_ramp_n=sum(int(a['peak_cam_N']==0) for a in active),
                angles_deg=angles,delta_deg=np.diff(angles).tolist(),events=records,
                threshold_check=scores,travel_deg=angle(end-1),
                max_drive_Nm=np.max(sign*w.drive[start:end])*.001)


def lobes(w,hz,cfg,start,end,sign,rate=RATE):
    """按压缩接触识别几何越坡，与速度门限无关。同一实体凸包可有多次瞬时分离。"""
    origin = w.theta[start-1]
    active = np.flatnonzero(w.cam[start:end]>0.)+start
    if not len(active):
        return []
    face = np.rint((w.theta[active]+cfg.phase)*cfg.teeth/math.tau).astype(int)
    groups = np.split(active,np.flatnonzero(np.diff(face)!=0)+1)
    results = []
    for ids in groups:
        a,b = int(ids[0]), int(ids[-1]+1)
        v = w[a:b]
        peak = int(np.argmax(sign*v.drive))
        angle = lambda i: (w.theta[i]-origin)*DEG*sign
        ym = int(np.argmax(abs(v.moment_back)))
        slow = intervals(abs(v.omega)<rate*.05)
        # Use measured motion before the actual contact, not a nominal angle.
        earlier = w[max(start,a-round(.12*hz)):a]
        rel = sign*(v.theta[0]-earlier.theta)*DEG
        sample = earlier[(rel>=.5)&(rel<2.)]
        base = float(np.median(sign*sample.drive)) if len(sample) else None
        increment = None if base is None else sign*v.drive[peak]-base
        turn = sign*(v.theta[-1]-v.theta[0])
        drive_work = np.sum(v.drive*v.omega)/hz
        results.append(dict(start_s=a/hz,end_s=b/hz,from_deg=angle(a),to_deg=angle(b-1),
                            contact_ms=len(ids)*1000/hz,n_contacts=1+int(np.sum(np.diff(ids)>1)),
                            D_entry_mm=v.D[0],D_at_peak_mm=v.D[peak],x_entry_mm=v.D[0]-v.S[0],
                            min_x_mm=np.min(v.D-v.S),peak_drive_Nm=sign*v.drive[peak]*.001,
                            peak_drive_deg=angle(a+peak),peak_back_Nm=abs(v.moment_back[ym])*.001,
                            peak_back_deg=angle(a+ym),peak_cam_N=v.cam.max(),peak_thread_N=v.thread.max(),
                            peak_back_axial_N=v.back_axial_N.max(),min_abs_speed_rad_s=min(abs(v.omega)),
                            longest_slow_ms=max((k-j for j,k in slow),default=0)*1000/hz,
                            lip_N_at_peak=v.lip[peak],D_exit_mm=v.D[-1],x_exit_mm=v.D[-1]-v.S[-1],
                            body_progress_mm=sign*(v.D[-1]-v.D[0]),screw_progress_mm=sign*(v.S[-1]-v.S[0]),
                            slip_angle_deg=turn*DEG,pre_drive_Nm=None if base is None else base*.001,
                            added_drive_Nm=None if base is None else increment*.001,
                            added_rim_force_N=None if base is None else increment/D.S['ring_out'],
                            approximate_contact_interval_input_mJ=drive_work))
    return results
