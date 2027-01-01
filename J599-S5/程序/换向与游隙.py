"""单插头推拉、中段 200° 脉冲、五轮推拉和首个受载斜坡后的反向试验。"""
from dataclasses import replace
from pathlib import Path
import argparse
import copy
import math
import numpy as np

from 同轴工具 import (D,zeros,cadence,check,sha,put,csv_write,first,DEFAULT,
                    DEG,prepare,sweep,snap,ungrip,earlier,REVERSE)
from 单头与空程 import free_turn

DAMP = .030
OLD_SMALL = .05633576177786841
PULSE = .25


def constant(rig,cmd_Nm,ms=10000,damping=DAMP,force=0.,rise_ms=0,previous_N=0.):
    u = zeros(ms)
    u[:,1] = force
    if rise_ms:
        a = .5-.5*np.cos(np.pi*np.arange(rise_ms+1)/rise_ms)
        u[:rise_ms+1,1] = previous_N+(force-previous_N)*a
    u[:,2] = cmd_Nm*1000.
    u[:,5] = damping*1000.
    return rig.advance(u)


def axial(rig,cmd_Nm,rise_ms=0,damping=DAMP):
    groups = []
    old = 0.
    for force in [35.,-35.]*5:
        groups.append(constant(rig,cmd_Nm,1000,damping,force,rise_ms,old))
        old = force
    return np.concatenate(groups).view(np.recarray)


def rates(hz):
    # Same convention as S4. Median resistance per actual angle sample plus
    # external dashpot budget for one revolution in ten seconds.
    single = free_turn(0.,-1,hz,gravity=9.81)
    med = single['median_running_Nm']
    return dict(gravity_m_s2=9.81,single_running_Nm=med,damper_Nms_rad=DAMP,
                damper_budget_Nm=DAMP*math.tau/10.,small_Nm=med+DAMP*math.tau/10.,
                S4_command_Nm=OLD_SMALL,pulse_Nm=PULSE,pulse_ms=30)


def reverse_crossing(cfg,hz,coarse):
    """从实际整程读取首个受载斜坡及其后 10°。复原至首个越过目标的原生步。
    不冻结此时仍存在的速度，也不把角度写回状态。
    """
    _,u = earlier()
    n = cadence(hz)
    ref = D.Rig(cfg,substeps=n)
    stop = round(REVERSE*1000)
    z = ref.advance(u[:stop+1])
    tight = z.theta[-1]
    # Use the previously recorded event when it reaches the original speed
    # criterion. Otherwise identify the first loaded ramp from measured force.
    ramps = coarse['loaded_reverse_ramps']
    if not ramps:
        raise RuntimeError('no loaded ramp in this fixture')
    ramp = ramps[0]
    event = next((a for a in coarse['loosen']['events'] if
                  a['surface']=='斜坡承载' and a['duration_ms']>=10.
                  and ramp['start_s']<=a['start_s']<=ramp['end_s']),None)
    first_deg = event['deg'] if event else ramp['from_deg']
    target = first_deg+10.
    tail = copy.deepcopy(ref)
    y = tail.advance(u[stop:])
    ix = first((tight-y.theta)*DEG>=target)
    if ix is None:
        raise RuntimeError('target after first ramp not reached')
    p = stop+ix
    if ix:
        ref.advance(u[stop:p+1])
    fine = copy.deepcopy(ref)
    fine.interval = 1./hz
    fine.substeps = 1
    grid = np.linspace(u[p],u[p+1],n+1)
    steps = copy.deepcopy(fine).advance(grid)
    j = first((tight-steps.theta)*DEG>=target)
    if j is None:
        raise RuntimeError('native replay missed crossing')
    fine.advance(grid[:j+2])
    fine.interval = .001
    fine.substeps = n
    measured = DEG*(tight-fine.q[2])
    return fine,dict(origin='首个斜坡近停' if event else '首个斜坡接触',first_deg=first_deg,
                     target_deg=target,actual_deg=measured,omega_rad_s=fine.v[2],
                     actual_overrun_deg=measured-target,t_s=fine.t,D_mm=fine.q[0],x_mm=fine.q[1],
                     state_hash=sha(snap(fine)),state=snap(fine).tolist())


def stationary_crossing(cfg,hz,target):
    """S4 的慢速准备方式。保留找不到静止目标时的误差，尤其满针越坡后的回落。"""
    _,u = earlier()
    step = round(REVERSE*1000)
    base = D.Rig(cfg,substeps=cadence(hz))
    z = base.advance(u[:step+1])
    tight = z.theta[-1]
    cmd = np.tile(u[step],(101,1))
    cmd[:,1] = np.linspace(cmd[0,1],0.,101)
    base.advance(cmd)
    goal = tight-target/DEG
    anchor = goal-2./DEG
    attempts = []
    best = None
    for _ in range(10):
        h = copy.deepcopy(base)
        h.advance(sweep(u[step,4],anchor))
        error = goal-h.q[2]
        attempts.append([anchor*DEG,error*DEG])
        if best is None or abs(error)<abs(best[0]):
            best = (error,anchor,h)
        if abs(DEG*error)<.003:
            break
        anchor += error
    error,anchor,h = best
    h.advance(ungrip(anchor))
    return h,dict(target_deg=target,actual_deg=DEG*(tight-h.q[2]),omega_rad_s=h.v[2],
                  attempts_anchor_and_error_deg=attempts,D_mm=h.q[0],x_mm=h.q[1],
                  state_hash=sha(snap(h)),state=snap(h).tolist())


class Campaign:
    def __init__(self,hz,code):
        self.code,self.hz = code,hz
        self.rows,self.pulls,self.series = [],[],{}

    def section(self,seed,root,group,name,cmd,*,ms=10000,push_pull=False,rise_ms=0,damping=DAMP,
                first_force=0.,keep=False):
        z = copy.deepcopy(seed)
        before = seed.q.copy()
        if push_pull:
            r = axial(z,cmd,rise_ms,damping)
        else:
            r = constant(z,cmd,ms,damping,rise_ms=rise_ms,previous_N=first_force)
        assert abs(z.t-seed.t-ms*.001)<1.e-8
        n = check(r)
        sense = 1 if group.startswith('首坡') else -1
        angle = sense*DEG*(r.theta-before[2])
        body = sense*(r.D-before[0])
        nut = sense*(r.S-before[0]+before[1])
        assert np.max(abs(body-nut-sense*(r.setback-before[1])))<1e-9
        rear = first(r.normal_back>0.)
        row = dict(case=self.code,hz=self.hz,group=group,stage=name,seconds=ms*.001,
                   command_Nm=cmd,damping_Nms_rad=damping,rise_ms=rise_ms,
                   direction='紧' if sense==1 else '松',turn_deg=angle[-1],
                   max_turn_deg=np.max(angle),angle_from_start_deg=sense*(r.theta[-1]-root[2])*DEG,
                   nut_mm=nut[-1],body_mm=body[-1],body_span_mm=np.ptp(r.D),
                   x_initial_mm=before[1],x_final_mm=r.setback[-1],
                   first_back_s=None if rear is None else .001*(rear+1),
                   absolute_peak_applied_Nm=max(r.peak_drive)*.001,
                   last_applied_Nm=r.drive[-1]*.001,last_speed_rad_s=r.omega[-1],
                   peak_abs_speed_rad_s=max(r.peak_abs_omega),
                   peak_abs_axial_speed_mm_s=max(r.peak_abs_v_S),
                   peak_thread_N=max(r.peak_thread),peak_front_N=max(r.peak_front),
                   peak_back_N=max(r.peak_back),peak_axial_input_N=max(r.peak_net_sleeve_N),
                   peak_pin_pairs=int(max(r.pin_pairs)),max_positive_contact_error_mJ=n['substep_positive_contact_error_mJ'],
                   initial_sha256=sha(snap(seed)),final_sha256=sha(snap(z)))
        self.rows.append(row)
        if push_pull:
            for i in range(5):
                a = r[i*2000:i*2000+2000]
                p,q = a[999],a[-1]
                self.pulls.append(dict(case=self.code,group=group,hz=self.hz,cycle=i+1,command_Nm=cmd,
                    push_N=35,pull_N=-35,push_s=1.,pull_s=1.,rise_ms=rise_ms,
                    x_push_mm=p.setback,x_pull_mm=q.setback,
                    x_endpoint_span_mm=q.setback-p.setback,x_range_mm=np.ptp(a.setback),
                    body_retreat_mm=p.D-q.D,nut_retreat_mm=p.S-q.S,
                    loosen_deg=DEG*(p.theta-q.theta),max_thread_N=max(a.peak_thread),
                    max_front_N=max(a.peak_front),max_back_N=max(a.peak_back)))
        if keep:
            channels = ['t','D','S','setback','theta','omega','drive','peak_drive','v','v_S',
                        'normal_thread','normal_front','normal_back','normal_cam',
                        'peak_thread','peak_front','peak_back','pin_pairs','shield_drag']
            self.series[group+'_'+name] = np.rec.fromarrays([r[key] for key in channels],names=channels)
        return z

    def single(self):
        cfg = D.Setup.for_build(self.code,mated=False,clamped_body=True)
        z = D.Rig(cfg,q0=D.initial(cfg,depth=-2.),substeps=cadence(self.hz))
        z.advance(zeros(250))
        self.section(z,z.q,'单插头','推拉',0.,push_pull=True,damping=0.,keep=True)
        self.section(z,z.q,'单插头缓变','推拉',0.,push_pull=True,damping=0.,rise_ms=100)
        # S4 smooth horizontal return test with no external or internal centring spring.
        x = replace(cfg,gravity=0.)
        h = D.Rig(x,q0=D.initial(x,depth=-2.),substeps=cadence(self.hz))
        t = np.arange(2601)*.001
        w = lambda a:.5-.5*np.cos(np.pi*np.clip(a,0.,1.))
        z = zeros(2600)
        z[:,1] = 35.*w(t/.1)*(1.-w((t-.30)/.2))-35.*w((t-.5)/.50)*(1.-w((t-1.25)/.35))
        r = h.advance(z)
        check(r)
        return dict(loaded_mm=r.setback[1249],zero_load_mm=r.setback[1599],
                    one_second_later_mm=r.setback[-1],last_half_second_span_mm=np.ptp(r.setback[-500:]))

    def run(self,loads,coarse,folder):
        code,hz = self.code,self.hz
        small = loads['small_Nm']
        cfg = D.Setup.for_build(code)
        z,start = prepare(cfg,hz,True)
        initial = z.q.copy()
        self.section(z,initial,'无脉冲','小扭矩',-small)
        low = self.section(z,initial,'低脉冲','脉冲',-.22,ms=30)
        self.section(low,initial,'低脉冲','小扭矩',-small)
        for group,fixed in [('自由',False),('夹紧本体',True)]:
            a = copy.deepcopy(z)
            a.cfg = replace(cfg,clamped_body=fixed)
            pulse = self.section(a,initial,group,'脉冲',-PULSE,ms=30,keep=True)
            self.section(pulse,initial,group,'零指令滑行',0.)
            hold = self.section(pulse,initial,group,'小扭矩',-small,keep=True)
            move = self.section(hold,initial,group,'推拉',-small,push_pull=True,keep=True)
            self.section(move,initial,group,'仅撤轴力',-small,keep=True)
            self.section(move,initial,group,'全撤',0.,damping=0.)
            if not fixed:
                self.section(pulse,initial,'S4绝对量','小扭矩',-OLD_SMALL)
                mild = self.section(hold,initial,'自由缓变','推拉',-small,push_pull=True,rise_ms=100)
                self.section(mild,initial,'自由缓变','仅撤轴力',-small,rise_ms=100,first_force=-35.)
        assert start['state_hash']==sha(snap(z))
        moving,entry = reverse_crossing(cfg,hz,coarse)
        stopped,settled = stationary_crossing(cfg,hz,entry['target_deg'])
        for label,point in [('首坡后立即',moving),('首坡后停稳',stopped)]:
            pulse = self.section(point,point.q,label,'脉冲',PULSE,ms=30,keep=True)
            self.section(pulse,point.q,label,'小扭矩',small,keep=True)
        report = dict(case=code,hz=hz,loads=loads,start=start,first=entry,
                      settled=settled,horizontal_return=self.single(),stages=self.rows,
                      pull_pairs=self.pulls)
        key = f'{code}_{hz}'
        put(folder/(key+'.json'),report)
        if hz==128000:
            np.savez_compressed(folder/(key+'.npz'),**self.series)
        return report


def full_set(dest=DEFAULT,hz_list=(64000,128000),builds='ABC'):
    from 整程核验 import record
    rows,cycles = [],[]
    for hz in hz_list:
        loads = rates(hz)
        for code in builds:
            r = Campaign(hz,code).run(loads,record(code,hz),dest/'换向')
            rows.extend(r['stages'])
            cycles.extend(r['pull_pairs'])
            print('换向',code,hz,'脉冲后起点',r['start']['actual_deg'],
                  '首坡后',r['first']['actual_deg'],r['settled']['actual_deg'],
                  [(a['stage'],round(a['turn_deg'],4)) for a in r['stages'] if a['group']=='自由'],flush=True)
    csv_write(dest/'换向/分段.csv',rows)
    csv_write(dest/'换向/推拉.csv',cycles)


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dest',type=Path,default=DEFAULT)
    args = ap.parse_args()
    full_set(args.dest)
