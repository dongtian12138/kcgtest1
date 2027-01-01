"""Report physical events separately from controller exits. This code runs after motion."""
import numpy as np
import pandas as pd
from branch.ready import read, require, sha
from twin.records import final_sample
from packets import validate

def first_hit(trace,field):
    active=trace[trace[field]>0.]
    if not len(active):return None
    q=active.iloc[0]
    return dict(s=q.t,body_mm=-q.item_z,nut_mm=-q.nut_z)

def score(p):
    pre=p/'pickup'
    a=p/'start'
    b=p/'finish'
    h=read(pre/'prefix.json')
    enter=read(a/'start.json')
    e=enter['log']
    require(e['reason']=='DEPTH' and h['status']=='READY','前段没有抵达接续状态')
    require(enter['prefix']==sha(pre/'index.json'),'取件记录与入键不一致')
    final_sample(a,e,1920)
    validate(a,dict(choice=enter['job'],input=enter['case'],entry=e,reason=e['reason'],command=[0.,0.]))
    req=read(b/'request.json')
    end=read(b/'end.json')
    require(end['result']=='recorded' and sha(b/'trajectory.csv')==end['trace'],'旋拧执行中止或记录不符')
    require(req['initial']==sha(a/'carry.npz') and req['insert']==15,'接续前状态或接触配置不符')
    v=pd.read_csv(b/'trajectory.csv')
    u=pd.read_csv(b/'phases.csv')
    f=pd.read_csv(b/'trajectory.csv.forces')
    g=f.iloc[:-1]
    last=f.iloc[-1]
    hz=int(req['sub'])*1920
    tc=np.fromfile(b/'trajectory.csv.ticks',dtype='<f8').reshape(-1,29)
    require(all(np.isfinite(t.to_numpy()).all() for t in (v,u,f)) and np.isfinite(tc).all(),'非有限记录')
    require(len(req['actions'])==len(u) and np.array_equal(g['index'],u.index[u.duration>0]),'动作集合不符')
    require(len(tc)==int(g.steps.sum())//(hz//240),'反馈数量')
    require(abs(h['time_s']+(e['ticks']+960)/1920.-g.t0.iloc[0])<1.e-7,'接续时刻')
    require(np.max(abs(tc[:,1]-g.t0.iloc[0]-(1+np.arange(len(tc)))/240.))<1.e-7,'反馈时刻')
    require(abs(v.t.iloc[-1]-end['t'])<1e-6 and abs(last.t1-end['t'])<1.e-7,'末时刻')
    require(np.max(abs(g.t1-g.t0-g.steps/hz))<1.e-7 and np.max(abs(g.t0.values[1:]-g.t1.values[:-1]))<1.e-7,'阶段时刻')
    require(last['index']==-1 and last.steps==3*hz and abs(last.t1-last.t0-3.)<1e-7,'无完整撤手记录')
    require(np.array_equal(g['index'].values, v['index'].unique()) and np.max(abs(g.depth1.values-v.groupby('index').last().item_z.values*-1.))<1e-7,'姿态与阶段不符')
    require(g.iloc[0].max_body>0 and g.iloc[-1].act==0,'始末状态')
    mesh=np.memmap(b/'trajectory.csv.mesh',mode='r',dtype='<f8').reshape(-1,4)
    require(len(mesh)==g.steps.sum() and np.isfinite(mesh).all(),'牙面复核步数或数值不符')
    observed=(mesh[:,2]>0)
    wrong=observed&(mesh[:,0]>1.e-7)
    require(abs(mesh[:,0].min()-g.min_gap.min())<1.e-7,'牙面间隙不同')
    k=np.rint((v.t.to_numpy()-g.t0.iloc[0])*hz).astype(np.int64)-1
    require(np.allclose(mesh[k,0],v.thread_gap,rtol=1.e-8,atol=1.e-7) and
            np.allclose(mesh[k,1],v.thread_normal,rtol=1.e-8,atol=1.e-7),'牙面记录与抽样值不同')
    geometry=read(p/'clearance.json')
    earlier=read(p/'early.json')
    require(earlier['steps']==h['steps']+e['ticks']+960,'启用牙面前积分步数不同')
    turn=g[g.act==6]
    handoff=u.iloc[1]
    first=turn.iloc[0]
    final=turn.iloc[-1]
    # Body release vs. first thread load. Use the pre-integration contact
    # solution and start-of-step time. Guide support is recorded separately.
    support=np.flatnonzero(mesh[:,1]>0.)
    opening=g.loc[g.act==2].iloc[0]
    open_i=int(np.rint((opening.t0-g.t0.iloc[0])*hz))
    loaded_i=int(support[0]) if len(support) else None
    release=int(opening.first_released)
    hold=v[v.t>=end['t']-3.]
    prefix_hist=pd.read_csv(pre/'history.csv')
    # Decode the recorded controller states; truth and load columns are diagnostics.
    with np.load(a/'tap.npz') as z:
        t=pd.DataFrame(z['values'],columns=z['columns'])
    stages=['air','land','lift','center','reload','seek','verify','hold','end','unstick']
    starts=t.loc[t.stage!=t.stage.shift()]
    events=[dict(name=stages[int(q.stage)],local_s=q.step/1920.,
                 absolute_s=h['time_s']+q.step/1920.,bins=int(q.bins),
                 axial_window_N=q.mean_z,twist_filtered_Nmm=q.filtered_c)
            for q in starts.itertuples()]
    regrip=next((int(i) for i,row in enumerate(req['actions']) if row[0]==3 and len(row)>9),None)
    command_drops=t.loc[(t.fall>=0.) & (t.fall!=t.fall.shift()),'fall'].tolist()
    measured=np.degrees(v.spin.iloc[-1]-v.spin.iloc[0])
    grasped=all(h['observations'][k] for k in ['proof_encoder','proof_seen'])
    load=bool((turn.hand_contact_steps>0).all() and (turn.max_jaws>0).all())
    secured=bool(last.min_thread>0 and last.min_pins==128 and last.max_seal>0)
    end_effector_clear=bool(last.hand_contact_steps==0 and last.max_body==last.max_jaws==0)
    pressing=bool(last.min_stop>0)
    seated=bool(g.max_stop.max()>0)
    verified_clear=bool(geometry['robot_pair_events']==0 and geometry['min_gap_mm']>0 and geometry['cable_reserve_mm']>0)
    # The pre-grasp to handover and seating events are physical. No arbitrary
    # speed, five-digit position, force level or commanded angle scores a success.
    checks=dict(lift_observed=bool(grasped),early_clear=earlier['thread_samples']==earlier['other_samples']==0,
        crossed_shoulder=bool(e['clear_15_t']>=0 and e['clear_85_t']>=0),
        thread_loaded=bool(g.thread_steps.sum()>0),ring_gripped=load,
        rotation_and_advance=bool(measured>0 and last.depth1>first.depth0),
        seat_reaction_seen=seated,pins_and_threads_retained=secured,
        opened_and_withdrawn=bool(end_effector_clear and v.hand_z.iloc[-1]>v[v['index']==final['index']].hand_z.iloc[-1]),
        sampled_geometry_clear=verified_clear,unexpected_pair_free=bool(g.extra_steps.sum()==0))
    # Absolute cable excursion over all stages, kept entirely out of control.
    with np.load(b/'carry.npz',allow_pickle=False) as post:
        cable_peak_deg=float(np.degrees(post['wire'][9]))
    cable_budget=h['request']['cell']['cable_turn_deg']
    checks['line_travel']=cable_peak_deg<=cable_budget
    checks['mesh_consistent']=not bool(wrong.any())
    if req['actions'][1][7]>0:
        checks['support_before_open']=bool(handoff.stop==1)
    assembled=all(checks.values())
    outcome='SEATED_AND_LOADED' if assembled and pressing else ('SEATED_THEN_RELAXED' if assembled else 'INCOMPLETE')
    return dict(outcome=outcome,checks=checks,seat_force_all_hold=pressing,early_check=earlier,
        mesh_ledger=dict(steps=len(mesh),crossing_steps=int(observed.sum()),missed=int(wrong.sum()),
                         unloaded_crossings=int((observed&(mesh[:,1]==0)).sum()),
                         max_intersection_segment_mm=float(mesh[:,3].max()),min_gap_mm=float(mesh[:,0].min())),
        cable_peak_deg=cable_peak_deg,cable_budget_deg=cable_budget,
        id=h['request']['index'],scene=h['request']['mode'],gravity_m_s2=-8.675951000931727 if h['request']['mode'].startswith('iss_') else h['request']['gravity'],
        frame_uniform_m_s2=h['request']['gravity'],
        steps=int(h['steps']+e['ticks']+960+g.steps.sum()),simulated_s=end['t'],finish_wall_s=end['wall'],
        images=[q['name'] for q in h['frames']],start_yaw_deg_diagnostic=e['initial_yaw'],
        contact_history=dict(events=events,guide_retries=max(0,sum(q['name']=='center' for q in events)-1),
            bypass_attempts=sum(q['name']=='unstick' for q in events),
            first_fall_in_each_search_s=command_drops,
            peak_relative_spin_deg=float(np.degrees(t.slip_c.abs().max())),
            initial_grip_relieved=bool(regrip is not None and u.duration.iloc[regrip]>0)),
        seek_clock_s=dict(scan=e['scan_start_s'],fall=e['fall_at'],confirm_turn_end=e['declared'],
            three_bins=e['stroke_at'],past_keys=e['clear_15_t'],beyond_shoulder=e['clear_85_t']),
        entry_packets=int(e['updates']),finish_packets=len(tc),pickup_s=h['time_s'],milestone_s=g.t0.iloc[0],
        at_switch_mm=g.depth0.iloc[0],nominal_handoff_mm=7.85,
        release_trace=dict(first_thread_step=loaded_i,
            first_thread_s_from_open=(None if loaded_i is None else (loaded_i-open_i)/hz),
            first_free_s_from_open=(release/hz if release>=0 else None),
            overlap_s=opening.load_overlap/hz,neither_s=opening.load_gap/hz,
            longest_neither_s=opening.longest_load_gap/hz,
            depth_before_open_mm=opening.depth0,depth_after_open_mm=opening.depth1,
            first_free_mm=(opening.first_released_z if release>=0 else None),
            peak_guide_N=opening.max_guide),
        first_sample_thread=first_hit(v,'thread_normal'),handoff_mm=handoff.depth,handoff_play_mm=handoff.play,
        handoff_reason='reaction' if handoff.stop==1 else 'nominal_motion',first_seat=first_hit(v,'stop_normal'),
        n_turns=len(turn),net_nut_deg=measured,commanded_turns_deg=u.turn_cmd.sum(),
        commanded_path_deg=u.turn_cmd.abs().sum(),
        reverse_strokes=[int(i) for i in u.index[u.turn_cmd<0.]],
        resisted_turns=[int(i) for i in turn['index'] if u.stop.iat[int(i)] in (3.,6.,8.,9.)],
        final_depth_mm=last.depth1,final_nut_mm=-v.nut_z.iloc[-1],end_play_mm=v.play.iloc[-1],
        hold=dict(steps=int(last.steps),duration_s=last.steps/hz,hand_contact_steps=int(last.hand_contact_steps),
            depth_mm=[last.min_depth,last.max_depth],nut_span_deg=np.degrees(last.max_spin-last.min_spin),
            thread_normal_sum_N=[last.min_thread,last.max_thread],stop_normal_sum_N=[last.min_stop,last.max_stop],
            pin_sites_in_loaded_groups_min=int(last.min_pins),leaf_sum_N=hold.clip_normal.mean(),seal_sum_N=hold.seal_normal.mean(),
            band_sum_N=hold.band_normal.mean(),speed_peak_mm_s=last.max_speed),
        motion=dict(twist_deg=max(e['twist_degrees'],float(prefix_hist.twist_peak.max()),np.degrees(v.twist.abs().max())),
            no_ring_during_rotation_steps=int(turn.no_ring.sum()),only_one_or_fewer_steps=int(turn.under_two.sum()),
            thread_penetration_mm=max(0.,-g.min_gap.min()),guide_penetration_mm=max(0.,-g.min_guide_gap.min()),
            digit_penetration_mm=max(0.,-g.min_jaw_gap.min()),max_play_mm=g.max_play.max(),peak_stop_N=g.max_stop.max(),
            peak_post_handoff_drive_Nm=g.max_drive_Nm.max(),peak_later_sensor_N=g.max_sensor_N.max(),
            peak_later_sensor_Nm=g.max_sensor_Nm.max(),max_clamp_N=g.max_jaws.max(),peak_body_speed_mm_s=g.max_speed.max(),
            peak_filtered_axial_N=g.max_filter_N.max(),peak_filtered_twist_Nmm=g.max_filter_Nmm.max(),
            solver_hz=hz,original_lookup_over_steps=int(g.over_20um.sum()),
            original_lookup_longest_within_action=int(g.streak_20um.max()),
            original_lookup_first_s=(float(g[g.over_20um>0].first_20um.min()) if g.over_20um.sum() else None),
            max_equivalent_load_loss_N=g.sum_loss_N.max(),max_equivalent_lost_couple_Nmm=g.sum_couple_Nmm.max()),
        geometry={k:geometry[k] for k in ('anchors','min_gap_mm','cable_reserve_mm','robot_pair_events')})
