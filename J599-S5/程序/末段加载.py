"""固定 4 s 接触状态分支，分开检查手柄角、实际螺母角和驱动限矩。"""
from dataclasses import replace
from pathlib import Path
import argparse
import copy
import math
import numpy as np

from 同轴工具 import (D,DEFAULT,DEG,TURN,END_TURN,HOLD_START,HOLD_END,REVERSE,
                    earlier,cadence,first,events,lobes,put,csv_write,snap,sha,check)


def trial(case,hz=128000,dest=DEFAULT):
    t,u = earlier()
    cfg = D.Setup.for_build(case)
    n = cadence(hz)
    z = D.Rig(cfg,substeps=n)
    # No reset of inertia, friction or compression at the branch.
    tick = 4000
    lead = z.advance(u[:tick+1])
    check(lead)
    before = snap(z)
    state_hash = sha(before)
    origin = lead.theta[np.flatnonzero(lead.normal_thread>0.)[0]]
    r,w = copy.deepcopy(z).advance(u[tick:round(1000*REVERSE)+1],native=True)
    seat = first(w.seat>0.)
    if seat is None:
        raise RuntimeError('reference never reached the shoulder')
    contact_t = 4.+(seat+1)/hz
    handle_touch = np.interp(contact_t,t,u[:,4])
    # The nominal 5° endpoint and the measured-seat +5° endpoint are distinct.
    # The latter uses a contact sensor for the fixture, not a robot policy.
    base = w.theta[seat]-math.radians(5.)
    i = first(w.theta>=base)
    actual = dict(case=case,hz=hz,t_seat_s=contact_t,
        actual_ring_deg=(w.theta[seat]-w.theta[i])*DEG,
        reference_deg=(handle_touch-np.interp(4.+(i+1)/hz,t,u[:,4]))*DEG,
        delta_D_mm=w.D[seat]-w.D[i],delta_S_mm=w.S[seat]-w.S[i],
        initial_D_mm=w.D[i],final_D_mm=w.D[seat],
        start_drive_Nm=w.drive[i]*.001,end_drive_Nm=w.drive[seat]*.001,
        start_front_N=w.front[i],end_front_N=w.front[seat],
        start_thread_N=w.thread[i],end_thread_N=w.thread[seat],
        entry_s=4.+(i+1)/hz)
    legs = [('S4原驱动',None,None),
            ('手柄名义一圈加5度',None,u[0,4]+math.radians(365.)),
            ('实际抵肩后手柄加5度',None,handle_touch+math.radians(5.)),
            ('限矩1.500',1.50,None),
            ('限矩0.878',.878,None)]
    rows = []
    folder = dest/'末段'
    folder.mkdir(exist_ok=True,parents=True)
    arrays = dict(state=before)
    ref = None
    for name,cap,stop in legs:
        h = copy.deepcopy(z)
        h.cfg = replace(cfg,drive_limit_Nm=cap)
        assert sha(snap(h))==state_hash
        plan = u[tick:].copy()
        if stop is not None:
            closing = t[tick:]<=REVERSE-.14
            plan[closing,4] = np.minimum(stop,plan[closing,4])
        tr,data = h.advance(plan,native=True)
        check(tr)
        trhold = (tr.t>HOLD_START+1e-10)&(tr.t<=HOLD_END+1e-10)
        assert trhold.sum()==230 and np.max(tr.peak_drive[trhold])==0.
        peak_idx = int(np.argmax(data.drive))
        if cap is not None:
            assert data.drive[peak_idx]*.001<=cap+1e-9
        if ref is None:
            ref = tr
        equal = first(tr!=ref,default=len(tr))
        opening = round((REVERSE-4.)*hz)
        lock = round((END_TURN-4.)*hz)-1
        reached = first(data.seat[:opening]>0.)
        unlock = first(abs(data.omega[opening:])>=1.55*.05,0)
        ring_extra = None
        input_extra = None
        touch_Nm = None
        if reached is not None:
            ring_extra = (data.theta[lock]-data.theta[reached])*DEG
            input_extra = (plan[:round(1000*HOLD_START)-tick,4].max()-np.interp(4.+(reached+1)/hz,t[tick:],plan[:,4]))*DEG
            touch_Nm = data.drive[reached]*.001
        clear = int(np.flatnonzero(data.S>=D.G.xy[:,1].min())[-1])+1
        q = events(data,hz,opening,len(data),-1,free=clear)
        cams = lobes(data,hz,h.cfg,opening,clear,-1)
        row = dict(case=case,hz=hz,variant=name,checkpoint_sha256=state_hash,
            input_sha256=sha(plan),positive_limit_Nm=cap,equal_ms_from_4s=equal,
            reference_span_deg=DEG*(plan[:round(1000*HOLD_START)-tick,4].max()-u[0,4]),
            ring_end_deg=DEG*(data.theta[lock]-origin),
            handle_added_after_seat_deg=input_extra,ring_added_after_seat_deg=ring_extra,
            shoulder_reached=reached is not None,torque_first_seat_Nm=touch_Nm,
            drive_peak_Nm=data.drive[peak_idx]*.001,
            peak_reference_unclipped_Nm=float(np.max((np.interp(tr.t,t[tick:],plan[:,4])-tr.theta)
                *np.interp(tr.t,t[tick:],plan[:,3])-tr.omega*np.interp(tr.t,t[tick:],plan[:,5]))*.001),
            peak_shoulder_N=np.max(tr.peak_seat),peak_thread_N=np.max(tr.peak_thread),
            max_D_mm=np.max(data.D),hold_min_stop_N=np.min(tr.min_seat_N[trhold]),
            hold_min_thread_N=np.min(tr.min_thread_N[trhold]),hold_input_peak_Nm=np.max(tr.peak_drive[trhold])*.001,
            hold_pairs=int(np.min(tr.pin_pairs[trhold])),hold_D_mm=float(tr.D[trhold][0]),
            hold_actual_deg=DEG*(tr.theta[trhold][0]-origin),
            breakaway_Nm=-.001*np.min(data.drive[opening:opening+max(unlock,1)]),
            reverse_peak_Nm=-.001*np.min(data.drive[opening:clear]),
            loaded_lobes=len(cams),near_stops=q['n'],on_ramp=q['n_on_ramp'],
            first_ramp_deg=cams[0]['from_deg'] if cams else None)
        rows.append(row)
        # Store the closing branch and zero-input hold at 1 ms. The remainder
        # of the reference waveform is unchanged for the entire release.
        end = round(1000*REVERSE)-tick
        cols = ['t','theta','omega','D','S','setback','drive','peak_drive','normal_thread',
                'normal_seat','normal_front','pin_axial','pin_pairs','lip','seal','shield_drag']
        arrays[name] = np.rec.fromarrays([tr[key][:end] for key in cols],names=cols)
        arrays[name+'_input'] = plan[:end+1]
    np.savez_compressed(folder/f'{case}_分支.npz',**arrays)
    put(folder/f'{case}_分支.json',dict(before_seat=actual,branches=rows))
    return actual,rows


def final_degrees(dest=DEFAULT):
    details,rows = [],[]
    for case in 'ABC':
        a,r = trial(case,dest=dest)
        details.append(a)
        rows.extend(r)
        print('末段',case,[(x['variant'],x['hold_min_stop_N']) for x in r],flush=True)
    csv_write(dest/'末段/螺母抵肩前五度.csv',details)
    csv_write(dest/'末段/同起点外驱.csv',rows)
    return rows


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dest',type=Path,default=DEFAULT)
    args = ap.parse_args()
    final_degrees(args.dest)
