"""T2–T5。未配接时去除插座、锁定本体、轴线水平。中段换向时释放本体。"""
from pathlib import Path
import argparse
from dataclasses import replace
import copy
import math

import numpy as np

from 同轴工具 import (D,zeros,cadence,check,events,lobes,slope_arm,sha,put,csv_write,
                    first,DEFAULT,RATE,DEG,prepare,sweep,snap)


def free_turn(force,sign,hz=128000,save=None,code='A',gravity=0.,**overrides):
    cfg = D.Setup.for_build(code,gravity=gravity,mated=False,clamped_body=True,**overrides)
    origin = 0.  # fixed to the plug datum, both senses and all forces
    state = D.initial(cfg,depth=-2.,x=cfg.play*.5,psi=origin)
    z = D.Rig(cfg,q0=state,substeps=cadence(hz))
    pre = zeros(300)
    pre[:,1] = force*np.minimum(1.,np.arange(len(pre))/100.)
    loaded = z.advance(pre)
    check(loaded)
    t = np.arange(4801)*.001
    plan = np.tile([0.,force,0.,3500.,origin,30.,0.],(len(t),1))
    plan[:,4] += sign*RATE*t
    r,w = z.advance(plan,native=True)
    # One complete actual 360-degree period, excluding start / end transients.
    # The reporting window is centred away from lobes in both directions.
    angle = sign*(w.theta-origin)*DEG
    a = first(angle>=18.)
    b = first(angle>=378.)
    if a is None or b is None:
        raise RuntimeError('insufficient actual rotation')
    x = w[a:b]
    assert np.ptp(r.D)==0. and np.max(r.peak_thread)==0. and np.max(r.peak_seat)==0.
    assert np.max(abs(r.shield_drag))+np.max(abs(r.lip))+np.max(abs(r.seal))+max(r.pin_pairs)==0.
    numerical = check(r)
    report = events(w,hz,a,b,sign)
    hits = [v for v in report['events'] if v['kind']=='行程中' and v['duration_ms']>=10.]
    ramps = lobes(w,hz,cfg,a,b,sign)
    indices = np.searchsorted(np.maximum.accumulate(angle),np.arange(18.,378.,.2))
    mean_drag = np.median(sign*w.drive[indices])*.001
    # Ring reaction is measured at the moving solid, excluding rotational inertia.
    # Bearing moment on the smooth front seat is purely tangential.
    m = slice((a+cadence(hz)-1)//cadence(hz),b//cadence(hz))
    front = np.max(r.peak_moment_front[m])*.001
    back = np.max(abs(x.moment_back))*.001
    expected = (cfg.play, cfg.play-cfg.height)
    ftotal = force+cfg.gravity*D.mat['ring']['mass_g']*.001
    calculated = (D.front_radius*cfg.mu_bearing*ftotal if ftotal>=0 else
                  -ftotal*slope_arm(cfg.mu_cam,height=cfg.height,
                                   half_width_deg=cfg.half_width_deg,crest_half_deg=cfg.crest_half_deg,crown_blend_deg=cfg.crown_blend_deg))*.001
    v = dict(case=code,hz=hz,force_N=force,sign=sign,gravity_m_s2=gravity,
             drive_peak_Nm=float(np.max(sign*x.drive)*.001),
             reaction_peak_Nm=float(max(front,back)),back_peak_Nm=float(back),
             arm_prediction_Nm=calculated,median_running_Nm=mean_drag,
             dwell_count=len(hits),loaded_lobes=len(ramps),minimum_abs_speed_rad_s=min(abs(x.omega)),
             actual_sampled_deg=report['travel_deg'],first_sample_deg=angle[a],last_sample_deg=angle[b-1],
             window_start_s=a/hz,window_end_s=b/hz,
             max_back_normal_N=np.max(x.back),max_front_normal_N=np.max(x.front),
             min_x_mm=np.min(x.D-x.S),max_x_mm=np.max(x.D-x.S),
             nominal_pad_gap_mm=expected[0],nominal_crest_gap_mm=expected[1],
             loaded_entry_deg=[h['from_deg'] for h in ramps],
             loaded_peak_deg=[h['peak_drive_deg'] for h in ramps],
             peak_spacing_deg=np.diff([h['peak_drive_deg'] for h in ramps]).tolist(),
             near_stop_deg=[h['deg'] for h in hits],dwell_ms=[h['duration_ms'] for h in hits],
             waveform_sha256=sha(plan),events=report,contacts=ramps,numerics=numerical)
    if save is not None:
        save.parent.mkdir(exist_ok=True,parents=True)
        np.savez_compressed(save.with_suffix('.npz'),trace=r,waveform=plan,preload=pre,q0=state)
        put(save.with_suffix('.json'),v)
    return v


def free_line(r):
    row = {k:v for k,v in r.items() if not isinstance(v,(dict,list))}
    for key in ('loaded_entry_deg','loaded_peak_deg','peak_spacing_deg','near_stop_deg','dwell_ms'):
        row[key]=' / '.join(f'{x:.6g}' for x in r[key])
    return row


def free_set(dest=DEFAULT,hz_list=(64000,128000,256000,512000)):
    directory = dest/'单插头'
    rows = []
    for hz in hz_list:
        for force in ((0.,5.,-3.,-20.,-25.,-30.) if hz==128000 else (0.,5.,-3.,-25.)):
            pair = []
            for sign in (1,-1):
                name = f'{force:+.0f}N_'+('顺' if sign>0 else '逆')
                r = free_turn(force,sign,hz,save=directory/name if hz==128000 else None)
                pair.append(free_line(r))
            for key in ('drive_peak_Nm','reaction_peak_Nm'):
                a,b = [p[key] for p in pair]
                for p in pair:
                    p['asymmetry_'+key.replace('_Nm','')+'_pct'] = (
                        None if (a+b)<1.e-6 else 200*abs(a-b)/(a+b))
            rows.extend(pair)
        print('T2–4',hz,flush=True)
    csv_write(directory/'双向整圈.csv',rows)
    put(directory/'整圈摘要.json',rows)
    return rows


def reversal_leg(rig,info,cmd_deg,hz,save=None):
    y = copy.deepcopy(rig)
    q0 = y.q.copy()
    plan = sweep(q0[2],q0[2]-cmd_deg/DEG)
    r,w = y.advance(plan,native=True)
    n = check(r)
    dx = w.D-w.S
    angle = DEG*(q0[2]-w.theta)
    shift = q0[0]-w.D
    nut = q0[0]-q0[1]-w.S
    assert max(abs(nut-shift-dx+q0[1]))<1e-9
    k = first(w.back>0.)
    end = len(w) if k is None else k+1
    value = dict(case=rig.cfg.build,hz=hz,command_deg=cmd_deg,state_hash=info['state_hash'],
                 at_start_D_mm=q0[0],x_start_mm=q0[1],angle_deg=angle[-1],
                 nut_retreat_mm=nut[-1],body_retreat_mm=shift[-1],x_end_mm=dx[-1],
                 first_back_deg=None if k is None else angle[k],
                 x_at_first_back_mm=None if k is None else dx[k],
                 body_at_first_back_mm=None if k is None else shift[k],
                 peak_to_first_back_Nm=np.max(abs(w.drive[:end]))*.001,
                 peak_total_Nm=np.max(abs(w.drive))*.001,peak_D_mm=np.max(abs(shift)),
                 input_sha256=sha(plan))
    for start,stop,name in [(0.,55.,'0_55'),(0.,59.,'0_59'),(5.,55.,'5_55'),(55.,59.,'55_59')]:
        ids = (angle>=start)&(angle<=stop)
        value['peak_drive_'+name+'_Nm'] = np.max(abs(w.drive[ids]))*.001 if ids.any() else None
        value['peak_body_'+name+'_mm'] = np.max(abs(shift[ids])) if ids.any() else None
    for deg in (5,9,30,55,58,59,60):
        ix = first(angle>=deg)
        value['x_'+str(deg)+'deg_mm'] = dx[ix] if ix is not None else None
    if save is not None:
        save.parent.mkdir(exist_ok=True,parents=True)
        put(save.with_suffix('.json'),dict(start=info,result=value,numerics=n))
        np.savez_compressed(save.with_suffix('.npz'),trace=r,waveform=plan,state=snap(rig))
    return value


def mid_set(dest=DEFAULT,hz=128000):
    folder = dest/'中段'
    rows = []
    for code in 'ABC':
        cfg = D.Setup.for_build(code)
        z,info = prepare(cfg,hz,False)
        # The 60-degree instruction is never extended mid-run. A separate
        # 70-degree trial locates first rear load when the 60-degree trial misses.
        for extent in (60,70):
            rows.append(reversal_leg(z,info,extent,hz,folder/f'{code}_{extent}度'))
        assert sha(snap(z))==info['state_hash']
        print('T5',code,rows[-2]['x_end_mm'],rows[-1]['first_back_deg'],flush=True)
    csv_write(folder/'换向.csv',rows)
    put(folder/'中段摘要.json',rows)
    return rows


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dest',type=Path,default=DEFAULT)
    args = ap.parse_args()
    free_set(args.dest)
    mid_set(args.dest)
