"""T6 整程与同一波形对照。计数只在轨迹生成后执行，不作为输入。"""
from dataclasses import asdict
from pathlib import Path
import argparse
import math
import numpy as np
from 同轴工具 import (D,check,earlier,events,lobes,cadence,sha,put,csv_write,
                    first,DEFAULT,RATE,TURN,REVERSE,END_TURN,HOLD_START,HOLD_END,DEG)


def record(code,hz=128000,tag='基准',offset=0.,rate=RATE,stiffness=3500.,damping=30.,
           trace=None,**kw):
    cfg = D.Setup.for_build(code,**kw)
    t,u = D.reference(rate,stiffness,damping,start_offset_deg=offset)
    if (rate,stiffness,damping,offset)==(RATE,3500.,30.,0.):
        assert np.array_equal(u,earlier()[1])
    shift = round(6.95/rate,3)-round(6.95/RATE,3)
    q = D.initial(cfg,psi=D.start_angle()+math.radians(offset))
    r,w = D.run(u,cfg,substeps=cadence(hz),q0=q,native=True)
    i = round(TURN*hz)
    j = round((END_TURN+shift)*hz)
    k = round((REVERSE+shift)*hz)
    hold = (r.t>HOLD_START+shift+1e-10)&(r.t<=HOLD_END+shift+1e-10)
    assert hold.sum()==230 and len(w)>k
    z = check(r)
    # A complete run starts without contact or stored energy.
    assert abs(z['rear_loss_mJ']+z['rear_work_mJ']+z['final_rear_storage_mJ'])<1e-6
    assert abs(z['contact_loss_mJ']+z['contact_work_mJ']+z['final_contact_storage_mJ'])<1e-5
    theta = w.theta[k-1]
    angle = lambda p: float((theta-w.theta[p])*DEG)
    touch = first(w.thread>0.)
    seat = first(w.seat>0.)
    onset = first(w.back[k:]>0.)
    last = int(np.flatnonzero(w.thread>0.)[-1])
    # Clearance bound: for S < min projected overlap depth, every angle is clear.
    depth_bound = D.G.xy[:,1].min()
    clear = int(np.flatnonzero(w.S>=depth_bound)[-1])+1
    clear_index = clear if clear<len(w) else None
    tighten = events(w,hz,i,j,1,rate=rate)
    loosen = events(w,hz,k,len(w),-1,rate=rate,free=clear)
    travel_stops = [a for a in loosen['events'] if a['kind']=='行程中' and a['duration_ms']>=10]
    initial = [a for a in loosen['events'] if a['kind']=='起动']
    release = first(abs(w.omega[k:])>=rate*.05,default=0)
    start_slice = slice(k,k+max(1,release))
    cam_passes = lobes(w,hz,cfg,k,clear,-1,rate)
    ramp_forward = lobes(w,hz,cfg,i,j,1,rate)
    # Continue observing the internal faces after the threads clear. A grip
    # applying axial pull can still load a fourth lobe on the isolated plug.
    free_ramps = lobes(w,hz,cfg,clear,len(w),-1,rate) if clear<len(w) else []
    for feature in free_ramps:
        for key in ('from_deg','to_deg','peak_drive_deg','peak_back_deg'):
            feature[key] += angle(clear-1)
    lip_idx = k+int(np.argmin(w.lip[k:clear]))
    has_lip = w.lip[lip_idx]<-1e-8
    lip = dict(min_return_N=float(w.lip[lip_idx]),negative=bool(has_lip))
    if has_lip:
        same = [x for x in travel_stops if x['start_s']<=(lip_idx+1)/hz<=x['end_s']]
        lip.update(D_mm=w.D[lip_idx],angle_deg=angle(lip_idx),t_s=(lip_idx+1)/hz,
                   drive_Nm=-w.drive[lip_idx]*.001,thread_N=w.thread[lip_idx],back_N=w.back[lip_idx],
                   ramp_N=w.cam[lip_idx],near_stop_at_minimum=bool(same))
    # Purely geometric estimates do not imply that either surface is carrying load.
    tooth = D.G.backlash
    hold_pairs = int(np.min(r.pin_pairs[hold]))
    summary = dict(version=D.config['version'],tag=tag,case=code,hz=hz,setup=asdict(cfg),
        input_sha256=sha(u),start_offset_deg=offset,phase_deg=cfg.phase*DEG,
        handle_speed_rad_s=rate,handle_k_Nm_rad=stiffness*.001,handle_damping_Nms_rad=damping*.001,
        travel_reference_deg=DEG*6.95,native_samples=len(w),native_sha256=sha(w),
        t_seat_s=None if seat is None else (seat+1)/hz,
        first_thread_s=(touch+1)/hz,first_thread_S_mm=w.S[touch],
        seat_angle_deg=None if seat is None else (w.theta[seat]-w.theta[touch])*DEG,
        seat_drive_Nm=None if seat is None else .001*w.drive[seat],
        preseat_peak_Nm=.001*np.max(w.drive[:seat if seat is not None else j]),
        through_seat_peak_Nm=.001*np.max(w.drive[:seat+1 if seat is not None else j]),
        postseat_peak_Nm=None if seat is None else .001*np.max(w.drive[seat:k]),
        seat_reference_angle_deg=None if seat is None else DEG*(np.interp((seat+1)/hz,t,u[:,4])-q[2]),
        seat_to_end_ring_deg=None if seat is None else DEG*(w.theta[j-1]-w.theta[seat]),
        shoulder_peak_N=np.max(r.peak_seat),max_D_mm=r.D.max(),
        hold_start_s=HOLD_START+shift,hold_end_s=HOLD_END+shift,
        hold_min_shoulder_N=np.min(r.min_seat_N[hold]),
        hold_min_thread_N=np.min(r.min_thread_N[hold]),hold_moment_Nm=np.max(r.peak_drive[hold])*.001,
        hold_pairs=hold_pairs,hold_drift_um=np.ptp(r.D[hold])*1000.,
        hold_D_mm=r.D[hold][0],hold_x_mm=r.setback[hold][0],
        reverse_start_s=REVERSE+shift,tight_theta_deg=theta*DEG,
        angular_relax_deg=(w.theta[j-1]-theta)*DEG,
        start_peak_Nm=-np.min(w.drive[start_slice])*.001,breakaway_ms=1000*release/hz,
        start_stop_events=initial,breakaway_to_clear_peak_Nm=-np.min(w.drive[k+release:clear])*.001,
        peak_reverse_to_clear_Nm=-np.min(w.drive[k:clear])*.001,
        peak_reverse_after_5deg_Nm=-np.min(w.drive[k:clear][(theta-w.theta[k:clear])*DEG>=5])*.001
            if angle(clear-1)>=5 else None,
        first_back_deg=None if onset is None else angle(k+onset),
        first_back_D_mm=None if onset is None else w.D[k+onset],last_force_deg=angle(last),
        last_force_s=(last+1)/hz,S_min_any_phase_mm=depth_bound,
        contact_to_clear_deg=None if clear_index is None else angle(clear_index),
        mesh_free_s=None if clear_index is None else (clear+1)/hz,
        angle_to_exit_deg=angle(-1) if r.D[-1]<=0 and r.S[-1]<=0 else None,
        end_clear=bool(r.D[-1]<=0 and r.S[-1]<=0),last_thread_N=r.normal_thread[-1],
        last_pairs=int(r.pin_pairs[-1]),D_final_mm=r.D[-1],S_final_mm=r.S[-1],
        time_end_s=r.t[-1],nominal_backlash_mm=tooth,
        nominal_empty_travel_deg=(cfg.play+tooth)*DEG/D.h,
        peak_speed_rad_s=np.max(r.peak_abs_omega),peak_shield_muN=np.max(r.shield_muN),
        peak_pin_N=np.max(r.peak_pin_axial),
        min_x_mm=r.setback.min(),max_x_mm=r.setback.max(),
        peak_loads_N={x:np.max(r['peak_'+x]) for x in ['front','back','cam','thread','seat']},
        peak_contact_moments_Nm={x:.001*np.max(r['peak_moment_'+x]) for x in ['front','back','cam','thread']},
        overlap_um={x:np.max(r['overlap_um_'+x]) for x in ['front','back','cam','thread','seat']},
        lip=lip,tighten=tighten,loosen=loosen,loaded_forward_ramps=ramp_forward,
        loaded_reverse_ramps=cam_passes,after_clear_ramps=free_ramps,numerics=z)
    summary['cycle_ok'] = bool(summary['end_clear'] and summary['hold_min_shoulder_N']>0.
        and summary['hold_min_thread_N']>0. and summary['hold_moment_Nm']==0.
        and hold_pairs==(128 if code=='C' else 0) and summary['last_pairs']==0
        and summary['last_thread_N']==0.)
    if trace is not None:
        path = Path(trace)
        path.parent.mkdir(exist_ok=True,parents=True)
        np.savez_compressed(path.with_suffix('.npz'),trace=r,waveform=u,q0=q,
                            waveform_columns=np.array(D.fields_input))
        cols = ['t','D','S','setback','theta','omega','drive','peak_drive','normal_thread',
                'normal_seat','normal_front','normal_back','normal_cam','moment_thread',
                'moment_back','moment_cam','detent_mm','back_axial_N','pin_axial','pin_pairs',
                'shield_ramp','shield_drag','lip','seal','peak_moment_back']
        ids = {0,len(r)-1,round(touch/hz*1000),int(np.argmax(r.drive)),int(np.argmin(r.drive))}
        if seat is not None:
            ids.add(seat//cadence(hz))
        for x in cam_passes:
            ids.update(range(round(1000*x['start_s'])-3,round(1000*x['end_s'])+5))
        keep = sorted(ids|set(range(0,len(r),10)))
        csv_write(path.with_suffix('.csv'),({c:r[c][m] for c in cols} for m in keep if 0<=m<len(r)))
        put(path.with_suffix('.json'),summary)
    return summary


def line(a):
    stops = [x for x in a['loosen']['events'] if x['kind']=='行程中' and x['duration_ms']>=10]
    ramps = a['loaded_reverse_ramps']
    ls = lambda values:' / '.join(f'{n:.5g}' for n in values)
    return dict(case=a['case'],tag=a['tag'],hz=a['hz'],cycle_ok=a['cycle_ok'],
        first_seat_deg=a['seat_angle_deg'],preseat_Nm=a['preseat_peak_Nm'],
        after_seat_Nm=a['postseat_peak_Nm'],hold_stop_N=a['hold_min_shoulder_N'],
        hold_thread_N=a['hold_min_thread_N'],hold_applied_Nm=a['hold_moment_Nm'],
        hold_pairs=a['hold_pairs'],tighten=a['tighten']['n'],loosen=a['loosen']['n'],
        on_ramp=a['loosen']['n_on_ramp'],loaded_lobes=len(ramps),
        raw_degrees=ls(x['deg'] for x in stops),raw_ms=ls(x['duration_ms'] for x in stops),
        lobe_degrees=ls(x['from_deg'] for x in ramps),lobe_drive_Nm=ls(x['peak_drive_Nm'] for x in ramps),
        lobe_reaction_Nm=ls(x['peak_back_Nm'] for x in ramps),
        breakaway_Nm=a['start_peak_Nm'],overall_reverse_Nm=a['peak_reverse_to_clear_Nm'],
        clearance_deg=a['contact_to_clear_deg'],last_force_deg=a['last_force_deg'],
        exit_deg=a['angle_to_exit_deg'],peak_thread_N=a['peak_loads_N']['thread'],
        peak_rear_N=a['peak_loads_N']['back'],max_positive_contact_error_mJ=a['numerics']['substep_positive_contact_error_mJ'],
        input_sha256=a['input_sha256'])


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model',choices=list('ABC'),default='A')
    ap.add_argument('--hz',type=int,default=128000)
    ap.add_argument('--out',type=Path)
    arg = ap.parse_args()
    result = record(arg.model,arg.hz,trace=arg.out or DEFAULT/f'{arg.model}_同轴')
    print(line(result))
