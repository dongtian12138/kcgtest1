"""Summarize recorded trials. No trajectory is rerun and no threshold is fit.

python 汇总.py <extracted 'test' directory> --out <new folder>
The separate live pair can be supplied with --examples <地面连续装配>.
"""
from pathlib import Path
import argparse,csv,hashlib,json,math
import numpy as np
import pandas as pd

CAMPAIGNS=('field21','contact21','refine21','wide21','rapid22','relief22','direct23',
           'station24','broad24','daily25','branch24b','cohort26','double28','reload29',
           'band30','repair31','budget33','resolve35','tilt36','flex40','recover42',
           'pulse43','strain45','rated47','joint48','field49','arc50','pitch51','low52',
           'ledge53','grip54','cold55','catch56','hold57','turn58','hand59','seat60',
           'pass62','vertex63','defer64','fold65','check66','cap69',
           'stroke74','relief75','circuit76','retain77','dwell80','handover81','hold87','cycle90','phase91',
           'quiet92','echo96','reset97','abut98','reverse101','inset102','pilot103')
def read(p):
    return json.loads(p.read_text()) if p.is_file() else {}
def sha(p):
    if not p.is_file():return ''
    with p.open('rb') as fp:return hashlib.file_digest(fp,'sha256').hexdigest()
def tables(dest,key,rows):
    if not rows:return
    columns=list(dict.fromkeys(k for row in rows for k in row))
    with (dest/(key+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=columns)
        w.writeheader();w.writerows(rows)
def nearest(e):
    # Diagnostic only. A gap near zero does not imply physical engagement.
    if e.get('scan_start_s',-1)<0 or e.get('angle_min',1)>e.get('angle_max',0):return None
    l=e['angle_min']+e['initial_yaw']
    h=e['angle_max']+e['initial_yaw']
    return min(max(l-360*k,0.,360*k-h) for k in range(math.floor(l/360),math.ceil(h/360)+1))

def signals(start,identifier):
    s=read(start/'start.json')
    if not s:return dict(identifier)
    l=s['log'];case=s['case'];opts=s['options']['tuning']
    with np.load(start/'tap.npz')as data:
        t=pd.DataFrame(data['values'],columns=data['columns'])
    air=t[(t.step>=97*8)&(t.step<=815*8)].packet_z
    n=int(opts['average_ticks'])
    airavg=air.rolling(n).mean()
    filt=airavg.std()
    trans=t.loc[t.stage!=t.stage.shift()]
    peak=float(np.rad2deg(t.slip_c.abs().max()))
    # A fall through the Euler singularity cannot be counted as rotational search.
    upright=(np.rad2deg(t.pose_a.abs().max())<90.)
    ds=trans[trans.stage==5].step.to_numpy()/1920
    before=t[t.stage==5]
    pressure=before.mean_z
    catch=int((trans.stage==9).sum())
    trials=int((trans.stage==6).sum())
    W=np.load(start/'carry.npz')
    stiffness=float(W['wire'][3]);W.close()
    shifted=float(s['job'].get('shift',0.))
    arc=float(s['job']['arc'])
    scanned=upright and len(ds)>0
    cov=lambda key:l.get(key) if scanned else None
    return dict(**identifier,seek_n=opts['seek_n'],guide_n=opts['guide_n'],try_n=opts['try_n'],
         hz=case.get('input_hz'),sigma_N=case.get('white_force'),source_step_N=case.get('source_force'),
         mu=case.get('mu'),cable_k_Nmm_rad=stiffness,initial_deg=l.get('initial_yaw'),
         arm_span_deg=arc,shift_deg=shifted,command_min_deg=shifted-arc,command_max_deg=shifted+arc,
         grasp_extra_rad=opts.get('close_preset',0.),grasp_gain=opts.get('close_gain',0.),
         scan_angles_valid=bool(scanned),first_scan_local_s=ds[0] if len(ds) else None,
         searches=len(ds),recenter=max(0,int((trans.stage==3).sum())-1),probe_count=trials,
         regain_after_trial=int(((trans.stage==4)&(trans.stage.shift()==6)).sum()),
         bypass_count=catch,air_sd_N=air.std(),air_window_sd_N=filt,
         window_samples=n,scan_mean_ground_truth_N=l.get('scan_reaction') if len(ds) else None,
         angle_lo_deg=cov('angle_min'),angle_hi_deg=cov('angle_max'),
         near_axis_deg=nearest(l) if upright else None,touched_deg=l.get('pressed_bins',0)/10. if upright else None,
         swept_deg=l.get('swept_bins',0)/10. if upright else None,
         peak_turn_line_Nmm=l.get('line_peak_mz'),peak_slip_deg=peak,
         span_twist_deg=l.get('twist_degrees'),clear_15=l.get('clear_15_t',-1)>=0,clear_85=l.get('clear_85_t',-1)>=0,
         reason=l['reason'],entry_mm=l.get('end_depth'),entry_s=l.get('elapsed_s'),
         raw_motion_sha=sha(start/'entry.csv'),packets_sha=sha(start/'packets.npz'))

def evaluate(path,name,label):
    ans=read(path/'result.json')
    meta=read(path/'input.json')
    src=read(path/'pickup/prefix.json')
    design=src.get('request',{})
    key=dict(batch=name,case=label,id=design.get('index'),mode=design.get('mode'))
    obs=signals(path/'start',key)
    if not ans:return None,obs,[]
    fit=ans.get('checks',{})
    motion=ans.get('motion',{})
    hold=ans.get('hold',{})
    when=read(path/'timing.json')
    if not when:when=read(path/'time.json')
    d=ans.get('first_sample_thread') or {}
    e=ans.get('first_seat') or {}
    geom=ans.get('geometry',{})
    q=meta.get('settings',{}).get('turn',{})
    n=obs.get('near_axis_deg')
    cfg=meta.get('settings',{}).get('cell',{})
    cap=cfg.get('finger_cap_nm',3.5 if name in ('rated47','pitch51','low52','ledge53') else 4.)
    recipe=read(path/'start/start.json').get('job',{})
    record=dict(key,outcome=ans['outcome'],abort=ans.get('reason'),failed='+'.join(k for k,v in fit.items() if not v),
        family=meta.get('scene',{}).get('mode'),motion_from_parent=meta.get('reuse',False),
        branch=bool(meta.get('branch')),cap_Nm=cap,ring_grip_mu=cfg.get('ring_grip_mu',.45),
        cable_budget_deg=cfg.get('cable_turn_deg',45.),requested_arc_deg=recipe.get('requested_arc',recipe.get('arc')),
        planned_arc_deg=recipe.get('arc'),shift_deg=recipe.get('shift',0),
        sweep_deg=obs.get('swept_deg'),contact_coverage_deg=obs.get('touched_deg'),slip_deg=obs.get('peak_slip_deg'),
        grasp_extra_rad=obs.get('grasp_extra_rad',0.),grasp_gain=obs.get('grasp_gain',0.),
        real_line_peak_deg=ans.get('cable_peak_deg'),
        grip_position_mm=q.get('z'),grip_range_mm=q.get('span_z'),early_N=q.get('early'),late_N=q.get('late'),
        checkpoint=meta.get('entry_only',False),max_turns=q.get('steps'),minimum_lead=q.get('lead_min'),
        support_extra_mm=q.get('support_extension_mm',0.),optical_check=q.get('check_lid',0),
        changed_grip_band_mm=q.get('band_mm',0.),defer_direction=meta.get('settings',{}).get('seek',{}).get('defer_first',0),
        mesh_crossing=ans.get('mesh_ledger',{}).get('crossing_steps'),
        mesh_lost=ans.get('mesh_ledger',{}).get('missed'),
        mesh_no_load=ans.get('mesh_ledger',{}).get('unloaded_crossings'),
        regains=obs.get('regain_after_trial'),seek_n=obs.get('seek_n'),source_hz=obs.get('hz'),noise_N=obs.get('sigma_N'),
        initial_deg=obs.get('initial_deg'),searched=(obs.get('searches',0)>0),near_axis_deg=n,
        clear_15=obs.get('clear_15',False),clear_85=obs.get('clear_85',False),
        entry=obs.get('reason'),bypasses=obs.get('bypass_count'),solver_hz=1920*meta.get('sub',2),
        stop_nm=q.get('hold_nm'),confirm_deg=q.get('confirm_deg'),switch_mm=ans.get('at_switch_mm'),
        thread_first_frame_mm=d.get('body_mm'),thread_first_frame_s=d.get('s'),handoff=ans.get('handoff_reason'),
        handoff_mm=ans.get('handoff_mm'),play_mm=ans.get('handoff_play_mm'),turns=ans.get('n_turns'),
        hand_cmd_deg=ans.get('commanded_turns_deg'),nut_net_deg=ans.get('net_nut_deg'),
        first_stop_s=e.get('s'),final_mm=ans.get('final_depth_mm'),final_nut_mm=ans.get('final_nut_mm'),
        min_stop_N=hold.get('stop_normal_sum_N',[None])[0],min_thread_N=hold.get('thread_normal_sum_N',[None])[0],
        min_pins=hold.get('pin_sites_in_loaded_groups_min'),hold_hand_steps=hold.get('hand_contact_steps'),
        min_jaw_fixture_mm=geom.get('min_gap_mm'),wire_bound_mm=geom.get('cable_reserve_mm'),
        robot_pair_events=geom.get('robot_pair_events'),thread_compression_mm=motion.get('thread_penetration_mm'),
        drive_peak_Nm=motion.get('peak_post_handoff_drive_Nm'),finger_gap_steps=motion.get('no_ring_during_rotation_steps'),
        wrist_peak_N=motion.get('peak_later_sensor_N'),wrist_peak_Nm=motion.get('peak_later_sensor_Nm'),
        sim_s=ans.get('simulated_s'),through_release_s=when.get('through_release_s'),
        path_review_s=when.get('review_s'),steps=ans.get('steps'),digest=sha(path/'result.json'))
    turns=[]
    if (path/'finish/phases.csv').is_file() and (path/'finish/trajectory.csv.forces').is_file():
        phase=pd.read_csv(path/'finish/phases.csv')
        totals=pd.read_csv(path/'finish/trajectory.csv.forces')
        # An aborted run can still have touched a shoulder or thread. Report completed
        # phases separately from the final hold, and never promote an incomplete run.
        g=totals[totals['index']>=0]
        n=1920*meta.get('sub',2)
        if not g.empty:
            record.update(phase_records=len(g),phases_completed_t=g.t1.iloc[-1],
                   contacted_thread=bool(g.max_thread.max()>0.),
                   contacted_stop=bool(g.max_stop.max()>0.),
                   motion_turns=int((g.act==6).sum()), motion_end_depth=g.depth1.iloc[-1],
                   angle_at_motion_end=np.degrees(g.spin1.iloc[-1]-g.spin0.iloc[0]),
                   worst_complete_phase_gap=g.min_gap.min(),
                   peak_stop_N=g.max_stop.max(),peak_thread_N=g.max_thread.max(),
                   turn_signal_order=int((phase.stop==8).sum()))
            if 'over_20um' in g:
                record.update(old_bound_ticks=int(g.over_20um.sum()),
                   old_bound_ms=1000.*g.over_20um.sum()/n,
                   old_bound_max_phase_streak=int(g.streak_20um.max()),
                   old_bound_peak_N=g.over_peak_N.max())
            if len(phase)>1 and phase.duration.iloc[1]>0:
                record.update(support_depth=phase.depth.iloc[1],support_play=phase.play.iloc[1],
                              switch_by_load=bool(phase.stop.iloc[1]==1))
        for j,s in enumerate(totals[totals.act==6].itertuples()):
            p=phase.iloc[s.index]
            turns.append(dict(key,turn=j+1,index=s.index,t0=s.t0,t1=s.t1,stop_code=int(p.stop),command_deg=p.turn_cmd,
                   actual_nut_deg=math.degrees(s.spin1-s.spin0),actual_body_start_mm=s.depth0,
                   actual_body_end_mm=s.depth1,encoder_advance_mm=p.advance_end,
                   wrist_z_peak_N=p.force,wrist_torque_peak_Nmm=p.torque,stop_max_N=s.max_stop))
    return record,obs,turns

def main():
    a=argparse.ArgumentParser();a.add_argument('test',type=Path)
    a.add_argument('--examples',type=Path);a.add_argument('--out',type=Path,required=True)
    o=a.parse_args(); dest=o.out
    dest.mkdir(exist_ok=True,parents=True)
    results=[];sensors=[];rotations=[];counts=[]
    candidates=[]
    if o.examples:
        for lbl in ['大错角全程','独立全程']:
            candidates.append((o.examples/lbl,'demo',lbl))
    for batch in CAMPAIGNS:
        for p in sorted((o.test/batch).glob('*/result.json')):
            candidates.append((p.parent,batch,p.parent.name))
    for k in ['restart26','soft26']:
        candidates.append((o.test/k,'resume',k))
    for p,b,tag in candidates:
        if not (p/'manifest.json').exists():continue
        row,obs,turns=evaluate(p,b,tag)
        if row is not None:
            results.append(row);sensors.append(obs);rotations.extend(turns)
    for a in ('meter','listen20'):
        for s in sorted((o.test/a).glob('[0-9][0-9][0-9][0-9]/*/start.json')):
            sensors.append(signals(s.parent,dict(batch=a,case=s.parent.name,id=int(s.parents[1].name),mode='earth_local_dress')))
    for s in sorted((o.test/'pass22').glob('*/start/start.json')):
        key=s.parents[1].name
        sensors.append(signals(s.parent,dict(batch='pass22',case=key,id=int(key[:4]),mode='earth_'+key[5:]+'_dress')))
    direct=[]
    for s in sorted((o.test/'proof61').glob('*/*/start.json')):
        p=s.parent
        info=read(s)['log']
        fault=p.name
        direct.append(dict(id=p.parent.name,fault=fault,reason=info['reason'],
            actual_end_mm=info['end_depth'],scanned=info['scan_start_s']>=0,
            contact_points=int(info['bar_contacts']),nonkey=int(info['bar_outside']),
            keys_bit_mask=int(info['bar_mask']),packets_sha=sha(p/'packets.npz'),trace_sha=sha(p/'entry.csv'),
            positions_sha=sha(p/'poses.npy')))
    tables(dest,'直接入键负例',direct)
    tables(dest,'按起点与版本复核',results)
    tables(dest,'寻键测量',sensors)
    tables(dest,'逐次换抓',rotations)
    for dataset,series in (('cohort26','固定方案'),('check66','第二轮固定')):
        fixed=[r for r in results if r['batch']==dataset]
        if not fixed:continue
        counts=[]
        for group in ['local','edge','uniform']:
            sub=[r for r in fixed if r['mode']=='earth_'+group+'_dress']
            ok=sum(r['outcome']=='SEATED_AND_LOADED' for r in sub)
            good=sum(r['outcome']=='SEATED_THEN_RELAXED' for r in sub)
            counts.append(dict(supply=group,records=len(sub),swept=sum(r['searched'] for r in sub),
                 near=sum(r['near_axis_deg'] is not None and r['near_axis_deg']<=1. for r in sub),
                 cleared=sum(r['clear_85'] for r in sub),entry=sum(r['entry']=='DEPTH' for r in sub),
                 reached_threads=sum(bool(r.get('contacted_thread')) for r in sub),
                 reached_stop=sum(bool(r.get('contacted_stop')) for r in sub),
                 reached_withdrawal=sum(r['min_pins'] is not None for r in sub),assembled=ok+good,loaded=ok,relaxed=good))
        tables(dest,series+'计数',counts)
        tables(dest,series+'逐件',fixed)
    print(len(results),len(sensors),len(rotations))
if __name__=='__main__':main()
