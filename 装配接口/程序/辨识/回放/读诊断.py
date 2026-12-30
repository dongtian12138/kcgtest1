"""Match diagnostics to this exact run, not just an identical STOP result."""
import math
from 硬件 import read,sha
def part(k):
    if '_pad_' in k or 'p0059'in k:return '胶垫'
    if 'p0058'in k:return '骨架'
    if 'p0062'in k:return '端部'
    return '其他末节件'
def diagnostics(proof,d,tape,strict):
    tag=d['name'];key=tag+'.json'
    inp=d['receipt']['current_input'];result=d['receipt']['trial_result']
    def readif(k,required=False):
        f=proof/k/key
        if not f.exists():
            if strict and required:raise FileNotFoundError(f)
            return None
        return read(f)
    record=readif('合力面',True)
    restore=readif('反馈',(tape/'finish/trajectory.csv.guard').is_file()and (tape/'finish/trajectory.csv.guard').stat().st_size>0)
    ext=readif('撤手延长',bool(d['hold']))
    peak=readif('力峰步长')
    loc=[None]*3
    if record:
        assert record['case']==tag and record['model']==d['model']and record['result']==result
        for u in record['events']:
            if not u['global_peak']:continue
            j=u['kit']-1
            # Nominal full-speed vector components are stored as float32.
            if u['peak_N']<d['forces']['峰N'][j]-max(5e-6,d['forces']['峰N'][j]*2e-7):continue
            assert math.isclose(u['peak_N'],d['forces']['峰N'][j],rel_tol=2e-7,abs_tol=5e-6)
            loc[j]={'s':u['time_s'],'parts':sorted(set(part(q['hand'])for q in u['proxy'])),
                    'contacts':len(u['proxy']),'step':u['tick'],'stage':u['phase']}
    elif strict:raise ValueError(tag)
    if strict:
        assert all(z is not None or f<=1e-6 for z,f in zip(loc,d['forces']['峰N'])),tag
    bridge=hold=step=None
    if restore:
        assert restore['name']==tag and restore['model']==d['model']and restore['run']==inp and restore['result']==result
        x=restore['decision'];assert x['独立重放最大差']==0 and x['采样量化时钟一致']
        assert (x['报文字段数'],x['重放字段数'])==(43,35)
        bridge=dict(ticks=x['采样拍数'],alarms=x['报警数'],clears=x['重置数'],permits=x['批准数'],
                    raw_frames=restore['valid_bridge_packets'],upper_count=restore['raw_max_count'],lower_count=restore['raw_min_count'],
                    causes=[q['reason']for q in restore['events']])
    if ext:
        assert ext['name']==tag and ext['source']==d['model']and ext['from_result']==result
        assert ext['station_sha']==sha(tape/'finish'/('trajectory.csv.at_'+str(ext['station'])) if ext['station'] else tape/'start/carry.npz')
        assert ext['same_first_3s'] and not ext['rescored']and ext['steps']==460800
        assert ext['quarter_sha']==sha(proof/'撤手延长'/(tag+'.csv'))
        x=ext['window'][-1];assert x['total']==460800
        ok=ext.get('late_control_ok')
        if 'combined_supported'in ext:
            assert ext['physical_supported']==x['supported']
            assert ext['combined_supported']==(x['supported']and ok)
        hold=dict(full=x['supported'],combined=ext.get('combined_supported'),control_ok=ok,
             code=ext.get('control_code'),alerts=ext.get('late_positive_alarms'),resets=ext.get('late_resets'),
             unloaded=x['bad_steps'],begin=x['first_bad_s'],
             low_stop=x['low_stop_N'],low_thread=x['low_thread_N'],pair=x['pair_min'],touching=x['touching_steps'])
    if peak:
        assert peak['name']==tag and peak['model']==d['model']and peak['input']==inp and peak['same_steps']
        assert peak['source']==result and not peak['score_replaced']
        for suffix,col in [('.csv','table'),('_接触.csv','peak_contacts'),('_窗口.npz','local_series')]:
            assert sha(proof/'力峰步长'/(tag+suffix))==peak[col]
        j=peak['kit_digit']-1
        step=dict(digit=j+1,from_s=peak['interval_s'][0],to_s=peak['interval_s'][1],
             full=peak['full_peak'],series=[[r['factor'],r['maximum'][j]]+
               [r['windows'][a][j]if r['windows'][a]else None for a in ('1ms_N','10ms_N','100ms_N')]+[r['impulse'][j]]
                for r in peak['measured']])
    motion=[]
    need=bool((d.get('force_check')or{}).get('thread'))
    path=readif('起牙',need);angle=readif('起牙相位',need);eye=readif('标定核对/正式')
    channel=readif('显示回读',True)
    if channel:
        assert channel['model']==d['model']and channel['trial']==d['receipt']['trial_manifest']
        assert channel['channels']==78 and channel['nodes']==33
        assert channel['case']==readif('导帧')['payload']
    if path and angle:
        assert path['name']==angle['name']==tag
        assert path['model']==angle['model']==d['model'] and angle['input']==path['input']==inp
        assert path['run_id']==angle['run_id']==d['receipt']['trial_manifest']
        assert not path['partial']and not angle['partial']and angle['parent']==path['script']
        assert len(path['points'])==len(angle['points'])
        for x,y in zip(path['points'],angle['points']):
            assert x['step']==y['step']and x['action']==y['action']
            a,=[u for u in path['actions']if u['action']==x['action']]
            test=y['registration']
            assert len(test)==8 and test[4]['type']=='as_run'and test[4]['tessellation_deg']==.25
            assert test[-1]['type']=='coaxial'
            motion.append(dict(action=x['action'],step=x['step'],N=x['N'],tilt=x['tilt_deg'],offset=x['lateral_mm'],
                   pairs=x['pairs'],reg=x['phase_deg'],s=x['t'],spin=a['spin_deg'],feed=a['body_feed_mm'],
                   step_deg=angle['step_deg'],tessellation_deg=test[4]['tessellation_deg'],
                   widths=[q['transition_width_deg']for q in test[4:]],counts=[q['sampled_open']for q in test[4:]],
                   initial=[q['nominal_open']for q in test[4:]],delta=[q['transition_width_deg']for q in test[:4]]))
    optics=None
    if eye:
        assert eye['model']==d['variant']and eye['trial']==tag
        assert eye['origin']==sha(tape/'pickup/depth.npz')
        profiles=eye['hypotheses'];source=profiles[eye['primary_profile']]['camera']
        optics=dict(view=eye['primary_profile'],error=source['xy_mm'],tilt=source['angle_deg'],
           old=profiles['reference']['camera']['xy_mm']if profiles.get('reference')else None)
    data=readif('端面密封',need);seal=None
    if data:
        assert data['name']==tag and data['model']==d['model']and data['input']==inp
        assert data['source_result']==result and data['step_input']==d['force_check']['thread']['thread_sha']
        assert data['physical_steps']==d['force_check']['thread']['steps']
        red=data['red_projected']
        best=next(v for v in data['observations']if 'max_seal'in v['reasons'])
        deep=next(v for v in data['observations']if 'deepest'in v['reasons'])
        assert abs(deep['body_mm']-d['force_check']['depth_extrema_mm'][1])<1.e-7
        seal=dict(peak=best['solved_seal_normal_sum_N'],edge=red['peak_min_overlap_mm'],
           edge_steps=red['total_steps'],unloaded_steps=red['steps_without_stop'],
           annular=data['outer_possible_steps'],lip_steps=data['lip_seal_only_steps'],
           max_lip_only=data['peak_solved_in_exclusive_lip_steps_N'],near=deep['min_metal_axial_gap_mm'],
           clearance=data['annulus_mm']-data['upper_annulus_depth_mm'],pin_at_depth=deep['units_loaded'],
           lip_ref=best['lip_reference_N'],outer_ref=best['annulus_reference_N'])
    sect=readif('连续导向');cert=readif('解析导向');approach=None
    if sect and cert:
        assert cert['continuous']==sha(proof/'连续导向'/key)
        assert sect['run_id']==d['receipt']['trial_manifest'] and d['grade']==sect['actual']=='STOP_KEY'
        assert sect['lp_samples']==len(cert['poses'])
        lines=sect['timing']
        assert sum(e['count']for e in lines)==sect['endpoint_frame_count']
        approx=[v['bound_um'] for v in cert['poses'] if v['positive']]
        approach=dict(screened=sect['near_frames'],at_six=sect['endpoint_frame_count'],lp=sect['lp_samples'],
             clear=sect['counts']['clear'],unresolved=sect['counts']['borderline'],open=cert['positive_count'],
             longest_s=max((e['span_s']for e in lines),default=0.),
             margin_um=[min(approx),max(approx)]if approx else None)
    flag=readif('撤手条件',bool(d['hold']));release=None
    if flag:
        actual=flag['actual'];old=flag['reference']
        assert actual['input']==inp and actual['result']==result
        assert old['result']==d['receipt']['original_result']and flag['model']==d['model']
        release=dict(missed=flag['simulation_approved_without_seating'],reference=actual['reference_mm'],
            accepts=len(actual['approved']),entries=actual['entries'],actual=actual['approved'][-1] if actual['approved']else None,
            old_accepted=len(old['approved']),old_min_stop=min(old['hold_stop_N']),rotation_deg=actual['rotation_deg'])
        observed=readif('回矩窗口',True)
        if observed:
            assert observed['approved']==sha(proof/'撤手条件'/key)and observed['result']==result
            assert observed['authority']==len(actual['approved'])
            used=[r for r in observed['windows']if r['used_for_approval']]
            if used:
                w=used[-1];assert w['turn']==release['actual']['turn']
                release['brake']=dict(force=w['braked_N'],torque=w['braked_Nm'],work=w['net_work_J'],probe=w['probe'])
    cable=readif('线束自距');span=None
    if cable:
        assert cable['input']==inp and cable['run']==d['receipt']['trial_manifest']
        assert cable['anchors']==d['wire']['frames'] and cable['frequency']==d['wire']['clock_hz']
        q=cable['fan_included']
        assert q['pair_checks']==435*cable['anchors']
        span=dict(bound=q['physical_envelope_lower_mm'],checks=q['pair_checks'],
                  uncertain=q['unresolved_intervals'],original=cable['original_all_lower_mm'],
                  uniform=cable['self_distance']['physical_envelope_lower_mm'])
    return dict(instant=loc,observer=bridge,extension=hold,refine=step,angles=motion,optics=optics,seal=seal,approach=approach,release=release,self_distance=span)
