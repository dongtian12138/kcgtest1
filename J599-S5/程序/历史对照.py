"""T7 旧机理独立对照。历史材料、惯量、垫圈与端齿同时恢复，不能解释成单项消融。"""
from pathlib import Path
import numpy as np
import argparse
import math

from 同轴工具 import D,DEFAULT,earlier,zeros,sweep,ungrip,cadence,sha,put,csv_write,intervals,first,DEG,REVERSE
from 同轴历史 import legacy as old


def old_model(code,hz=128000):
    _,u = earlier()
    cfg = old.Setup.for_build(code)
    sub = cadence(hz)
    r = old.run(u,cfg,substeps=sub)
    k = round(REVERSE*1000)
    def stops(w,ref,sign):
        angles = sign*(w.theta-ref)*DEG
        pairs = intervals(abs(w.omega)<.05*1.55)
        return [angles[a] for a,b in pairs if a>0 and b<len(w) and b-a>=10]
    last = np.flatnonzero(r.normal_thread>0.)[-1]+1
    end = np.flatnonzero(r.D-r.setback>=D.G.xy[:,1].min())[-1]+1
    # Free sleeve in an isolated, horizontal clamp. No axial operator force.
    h = old.Setup.for_build(code,gravity=0.,clamp=True)
    z = old.Rig(h,q0=old.initial(h,-2.,0.),substeps=sub)
    z.advance(zeros(250))
    t = np.arange(4801)*.001
    a = np.tile([0.,0.,0.,3500.,0.,30.,0.],(len(t),1))
    a[:,4] = -1.55*t
    free = z.advance(a)
    assert max(free.normal_thread)==0. and np.ptp(free.D)==0.
    sel = (-free.theta*DEG>=18.)&(-free.theta*DEG<378.)
    # Matched midstroke protocol. No commanded setback or D in either model.
    z = old.Rig(cfg,substeps=sub)
    lead = z.advance(u[:2651])
    origin = lead.theta[np.flatnonzero(lead.normal_thread>0.)[0]]
    goal = origin+math.tau-(D.S['shoulder']-12.5)/D.h
    import copy
    handle = goal
    for _ in range(10):
        other = copy.deepcopy(z)
        approach = sweep(u[2650,4],handle)
        other.advance(approach)
        err = goal-other.q[2]
        if abs(err*DEG)<.002:
            break
        handle += err
    other.advance(ungrip(handle))
    before = other.q.copy()
    change = other.advance(sweep(before[2],before[2]-math.radians(60)))
    spring = old._tables(cfg.variant)[0]
    force = np.interp(cfg.pre,spring[:,0],spring[:,1])
    load = cfg.mu_shield*old._tables(cfg.variant)[3][-1,2]
    equilibrium = np.interp(load,spring[:,1],spring[:,0])-cfg.pre
    return dict(case=code,hz=hz,input_sha256=sha(u),pre_mm=cfg.pre,zero_shift_preload_N=force,
        old_emi_drag_N=load,flat_washer_only_emi_equilibrium_mm=equilibrium,
        kinematic_play_mm=old.S['ring_free_travel'],
        old_free_CCW_peak_Nm=.001*max(free.peak_drive[sel]),
        old_free_CCW_near_stops_deg=stops(free[sel],0.,-1),
        old_mated_near_stops_deg=stops(r[k:last],r.theta[k-1],-1),
        last_load_deg=DEG*(r.theta[k-1]-r.theta[last-1]),
        angle_all_clear_deg=DEG*(r.theta[k-1]-r.theta[end-1]),
        overall_max_x_mm=max(r.setback),D_final_mm=r.D[-1],
        mid_start_D_mm=before[0],mid_start_x_mm=before[1],mid_actual_deg=(before[2]-change.theta[-1])*DEG,
        mid_body_retreat_mm=before[0]-change.D[-1],mid_nut_retreat_mm=before[0]-before[1]-change.D[-1]+change.setback[-1],
        mid_end_x_mm=change.setback[-1],mid_delta_x_mm=change.setback[-1]-before[1],
        mid_unspent_fraction=1.-(change.setback[-1]-before[1])/old.S['ring_free_travel'])


def run_old(dest=DEFAULT):
    rows = [old_model(code) for code in 'ABC']
    put(dest/'历史/S3复跑.json',rows)
    csv_write(dest/'历史/S3复跑.csv',rows)
    return rows


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dest',type=Path,default=DEFAULT)
    print(run_old(p.parse_args().dest))
