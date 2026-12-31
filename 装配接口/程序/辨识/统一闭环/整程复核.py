"""Portable cross-check of common controller, observer, forces and departure.
Python 3.11+, standard library only. This does not simulate a trial."""
from 支点 import *
import copy,math,statistics
from 同一控制核验 import against_reference
from 同版离线复核 import online
from 比对实参 import EXTERNAL
TAGS=('A_L01','A_L05','A_L09','A_L13','A_L17')

def same(v,complete=True):
    top=BASE.parent/v
    plan=top/'统一登记.json';s=read(plan)
    assert s['version']==v and s['parent']==sha(BASE/'统一登记.json')
    prior=read(BASE/'统一登记.json')
    assert s['order']==sha(BASE.parent/'追加顺序.json') and s['launcher']==sha(Q/'顺序入口.py')
    assert all(sha(HERE/k)==h for k,h in s['generator'].items())
    assert s['common_toml']==prior['common_toml']and s['parameters']==prior['parameters']
    assert s['actions']==prior['actions']and s['expanded']==prior['expanded']
    from 配置核对 import model_rules
    model_rules(s)
    from 编译复核 import validate as verified_build
    verified_build(v)
    assert s['source_patch']==sha(top/'运行差异.patch')and s['bench_reference']==sha(OUT/'标尺.json')
    assert len(s['candidate']['native'])==6 and s['candidate']['files']==155
    for k,h in prior['candidate']['components'].items():
        if k not in s['changes']:assert s['candidate']['components'][k]==h
    assert s['cases']==[dict(x,extra=False)for x in prior['cases']]
    assert tuple(k['tag']for k in s['cases'])==TAGS
    audit=read(top/'本机包回读.json')
    assert audit['registration']==sha(plan)and audit['source']==s['candidate']['source']
    assert audit['actions']==s['actions'] and audit['controllers']==s['expanded']
    assert len(audit['bin'])==6 and all(x['byte_equal']for x in audit['bin'].values())
    assert {x['sha']for x in audit['bin'].values()}==set(s['candidate']['native'].values())
    assert audit['metal_pairs']==0 and audit['target']=='A' and audit['optical_input_fields']==['inputs']
    roll=read(top/'实参.json')
    assert roll['registration']==sha(plan)and roll['all_started'] and roll['profiles']==1 and roll['same_control']
    assert roll['observer']==sha(Q/'顺序实参.py')and all(set(x)<=EXTERNAL for x in roll['observed_delta'].values())
    assert [x['name']for x in roll['data']]==list(TAGS)
    assert all(len({r[k]for r in roll['data']})==1 for k in ('model','controller','machine','assembly','grade','guard','physical','harness','handwire','sensors','program'))
    assert len({r['input']for r in roll['data']})==5
    if complete:assert roll['complete_motion_logs']and roll['plans']==1
    for r,x in zip(roll['data'],s['cases'],strict=True):
        against_reference(v,s,r,x)
        if complete:
            assert r==read(top/'装载实测'/(r['name']+'.json'))
            assert r['plan']['n']==489 and r['route']['stop']=='DEPTH'
            originals=read(BASE/'实参.json')['data']
            prev,=[x for x in originals if x['name']==r['name']]
            diff1={k for k in r['pickup']if prev['pickup'][k]!=r['pickup'][k]}
            diff2={k for k in r['route']if prev['route'][k]!=r['route'][k]}
            assert diff1<={'sample'}and diff2<={'input_file'}
            k=r['name']+'.json';case=read(top/'入场比对'/k)
            assert case['source']==sha(BASE/'地面/整程'/k)
            assert case['program']==sha(HERE/'起步比对.py') and case['input']==sha(top/'装载实测'/k)
            assert case['matched']['start/packets.npz']==r['route']['packets']
            assert case['matched']['pickup/depth.npz']==r['pickup']['raw'] and case['fresh']
            assert set(case['wall_time_metadata'])<={'pickup/history.csv','pickup/index.json','pickup/prefix.json','start/start.json'}
        for k in ['model','assembly','actual','fresh','scene','guard','harness','cell','name','plan']:
            y=copy.deepcopy(r)
            if k=='fresh':y['fresh']=False
            elif k=='cell':y['cell']['cable_turn_deg']+=1
            elif k=='plan':
                if 'plan'not in r:continue
                y['plan']['actions']='invalid'
            elif k=='actual':y[k]['turn.span']-=1e-7
            else:y[k]='invalid'
            try:against_reference(v,s,y,x)
            except (KeyError,ValueError,AssertionError):continue
            raise ValueError('mutation escaped identity check '+k)
    name=s['name'];selected=OUT/'短段预选'/(name+'_复核.json')
    assert s['pilot_summary']==sha(selected)and read(selected)['all_terminal']and not read(selected)['full_trial']
    assert [x['tag']for x in s['short_gate']]==list(TAGS)
    for x in s['short_gate']:
        f=OUT/'短段核对'/name/(x['id']+'.json')
        q=read(f)
        assert x['test']==sha(f) and x['signed']==q['source']==sha(OUT/'短段'/name/f.name)
        assert q['motion_digest']==s['controller_delta']and q['terminal_observed']and not q['score']
    for x in s['other_slices']:
        f=OUT/'短段核对'/name/(x['key']+'.json')
        assert sha(f)==x['sha'] and read(f)['motion_digest']==s['controller_delta']
        if not read(f)['final_stop_N']:assert not x['permitted']
    return s,roll

def audit_case(v,a,full=True):
    top=BASE.parent/v;tag=a['name'];d=top/'地面';fn=tag+'.json'
    path=lambda k:d/k/fn
    obj=lambda k:read(path(k))
    z=obj('整程');c=z['receipt']
    assert z['script']==sha(HERE/'独立核实.py')and z['base_reader']==sha(HERE.parent/'复握/整程存证.py')
    assert c['control_lock']==sha(top/'统一登记.json')and c['registered_motion']==a['controller']
    assert c['current_input']==a['input'] and z['mission']==a['assembly']and z['controller']==a['guard']
    assert c['audit']==sha(Q/'顺序核查.py')and c['original_hz']==[1920,7680]and c['frame_rate']==240
    assert c['matching_scene']and c['matching_settings']and c['matching_original_cell']and c['matching_harness']
    assert c['score']==z['grade']and z['pin_pairs']==0 and z['original_evaluator_unchanged']
    assert not z['passed'] and not z['part_of_registered_L_score']
    assert z['wire']['nodes']==33 and z['wire']['cores']==32 and z['wire']['clock_hz']==240
    if z['native_ok']:online(v,a,full)
    else:assert z['native_rc']!=0 and not z['mechanical_observation']
    p=obj('测功复算');ev=z['witness_epochs'];assert p['actual']==c['trial_result']and p['receipt']==ev
    assert p['post']==sha(HERE/'末段判读.py') and p['windows']['script']==sha(HERE/'回读测功.py')
    assert p['windows']['manifest']==c['trial_manifest']
    if full and 'observer'in read(top/'统一登记.json'):
        sig=obj('测矩渠道')
        assert sig['source']==c['trial_manifest'] and sig['base']==sha(path('整程'))
        assert sig['method']==sha(HERE/'动窗实测.py')and sig['limits']==sha(path('放行边界'))
        assert sig['measure']==sha(OUT/'通道复核'/v/fn)
        expert=obj('牵引复算')
        assert expert['trial']==c['trial_manifest'] and expert['observer']==sha(HERE/'牵引复算.py')
        assert read(OUT/'时窗复核'/v/fn)['channel']==sig['measure']
        spec=read(top/'统一登记.json')
        for point in expert['reserve_observations']:
            if spec.get('allocation')=='limited_share':assert point['scalar_feasible']==point['screened']
            if point['granted']:
                assert point['screened']and point['final_open_N']>0 and point['working_teeth_N']>0
                assert point['hand_in_open']==0 and point['measured_Nm']>point['criterion_Nm']
        if spec.get('proof_measure')=='stroke_work':
            tests=p['windows']['data']
            for w in tests:
                assert math.isclose(w['load_ref_Nm']-w['signal_min_Nm'],.55)
                if w['actual_permit']:
                    assert w['work_J']>w['min_work_J']and w['moving_Nm']>w['signal_min_Nm']
    assert z['witness_order']=='same_grasp_directional_proof'
    assert len(z['regrasp'])==len(ev['entries']) and all(x['repeat']=='0'for x in z['regrasp'])
    used=[x for x in ev['entries']if x['permitted']]
    assert len(used)<=1
    if used:
        u=used[0];assert u==ev['entries'][-1] and ev['permitted']==dict(turn=u['turn'],open=u['open'])
        assert u['open']==u['turn']+5 and u['eligible']and u['views']==1 and not u['alarm']
        assert all(u[k]for k in ('balanced','strong','work','valid'))
        calc,=[x for x in p['windows']['data']if x['actual_permit']]
        assert calc['turn']==u['turn']and calc['opening']==u['open']
        assert min(calc['margin'].values())>=0 and calc['proposed_before_camera']
    else:assert not ev['permitted']
    peaks=obj('受力全窗');assert peaks['trial']==c['trial_manifest']and peaks['source']==sha(path('整程'))
    assert peaks['reader']==sha(HERE/'受力全窗.py') and peaks['actual_steps']==z['steps']
    assert [y['finger']for y in peaks['all']]==['F1','F2','F3']
    assert peaks['peak_N']==[f['windows']['0']['N']for f in peaks['all']]
    assert max(peaks['peak_N'])==peaks['max_N']
    if not any(i['fixed_steps']for i in z['simultaneous']):
        for i,x in enumerate(peaks['all']):
            assert abs(peaks['peak_N'][i]-z['forces']['峰N'][i])<2e-5
            assert abs(x['above30_ms']/1000-z['forces']['超30秒'][i])<1e-8
    if not full:return
    k=obj('开手逐次');assert k['source']==sha(path('整程'))and k['manifest']==c['trial_manifest']
    assert (used[0]['open']if used else None)==k['release']
    sensor=obj('观测重算');assert sensor['source']==sha(path('整程'))and sensor['program']==sha(HERE/'观测重算.py')
    boundary=obj('放行边界');assert boundary['source']==sha(path('整程'))and boundary['manifest']==c['trial_manifest']
    assert boundary['code']==sha(HERE/'放行边界.py') and boundary['evaluated']==len(p['windows']['data'])
    assert len([b for b in boundary['observed'] if b['decision']])==len(used)
    drive=obj('指令与驱动');assert drive['trial']==c['trial_manifest']and drive['program']==sha(Q/'指令与驱动.py')
    guard=obj('保护回读');assert guard['evidence']==sha(path('指令与驱动'))and guard['code']==sha(Q/'保护回读.py')
    assert guard['onsets']==len(boundary['alarms'])
    if v=='G14':
        from 片段外推 import audit as compare_to_preview
        compare_to_preview(v,tag)
    if read(top/'统一登记.json').get('charge')=='increment':
        passive=obj('压紧回读')
        assert passive['program']==sha(HERE/'压紧回读.py')and passive['observer']==sha(HERE/'压紧回读.cpp')
        assert passive['manifest']==c['trial_manifest'] and passive['physical_steps']==c['late']
        assert (passive['inputs'],passive['tail_steps'])==divmod(c['late'],32)
        assert passive['first_tick']==32 and passive['last_tick']==c['late']-passive['tail_steps']
        assert passive['header']==a['guard']and passive['guard']==drive['verified_files']['finish/trajectory.csv.guard']
        assert passive['changed_relief']==passive['changed_guard']==0
        assert passive['reconstructed_max_abs']<2.e-8 and passive['largest_scale_difference']<1.e-7
        assert 0<=passive['modified_packets']<=passive['opportunities']<=passive['inputs']
        for orig,issued_increment,rem in zip(*(passive[k]for k in ('F123_requested_mrad','F123_issued_mrad','F123_removed_mrad')),strict=True):
            assert orig>=issued_increment-1.e-7 and abs(orig-issued_increment-rem)<1.e-6
    assert obj('步末反力')['steps']==c['late']
    assert obj('腕座净空')['relative_dofs']==0 and obj('手臂安装')['rigid_error_mm']<1e-6
    assert obj('逐帧指面')['steps']==z['steps'] and obj('全程止推')['records']==z['steps']
    assert obj('逐帧指面')['max_gap_lower_mm']<=obj('逐帧指面')['threshold_mm']
    trials=obj('支点比对')
    assert trials['result']==sha(path('整程'))and trials['program']==sha(HERE/'支点比对.py')
    load=obj('同窗传矩')
    assert load['program']==sha(HERE/'同窗传矩.py') and load['source']==sha(path('整程'))
    for seg in load['windows']:
        assert seg['samples']==768 and seg['max_closure_Nm']<2.e-6
        assert abs(seg['moment_Nm']-seg['from_normal_Nm']-seg['from_friction_Nm'])<2.e-6
    true=obj('过程证据')
    assert true['code']==sha(HERE/'过程证据.py') and true['registered']==sha(path('整程'))
    assert true['historical']==sha(BASE/'地面/整程'/fn)
    assert true['loaded_reverse']==obj('反向运动')['loaded_reverse_command']
    view=obj('深度复查')
    assert view['program']==sha(HERE/'深度复查.py')and view['select']==sha(path('观测重算'))
    assert all(not any(t['missing_compatibility'].values())for t in view['tests'])
    if z['mechanical_observation']:
        assert true['first']['step']<true['permission']['first']
        assert true['permission']['simultaneous_steps']==true['permission']['n']and not true['permission']['hand_steps']
        assert len([row for row in load['windows']if row['approved']])==1
        assert used and z['hold']['steps']==23040 and z['departure'][0]['observed']=='CLEAR'
        assert z['clearance']['robot_pair_events']==0 and z['clearance']['cable_reserve_mm']>=0
        assert z['hand_cable']['交叠记录数']==0 and not z['cable_ledger']['geometric_overlaps']
        assert k['openings'][-1]['contact_all_open']and not k['approved_before_contact']
        assert k['openings'][-1]['hand_free_all_open']and calc['stop_N']>0 and calc['thread_N']>0
        assert obj('试提')['encoder_ok'] and obj('受载寻键')['pressed_bins']>0 and drive['wire']['remaining_deg']>=0
        assert sensor['view_choice'][-1]['available'] and sensor['view_choice'][-1]['open']==used[0]['open']
        assert obj('双相机覆盖')['checks'][-1]['compatible']
        aa=read(top/'光学'/(tag+'_full.json'))
        assert z['cameras']['report']==sha(top/'光学'/(tag+'_full.json'))and aa['compatible']
        assert aa['read']==used[0]['open'] and aa['mount']==read(top/'本机包回读.json')['assets']['腕座.js']
        assert aa['record']==z['regrasp_sha'] and aa['snapshot']==z['cameras']['exposure']
        y=obj('离手保持');assert y['observed']==y['windows'][-1]['supported']and y['windows'][-1]['total']==460800
        assert y['windows'][-1]['to_s']==60 and obj('离手转角')['evidence']==sha(path('离手保持'))
    for span in (0,100):
        trace=read(d/'步长细化'/tag/(str(span)+'.json'))
        assert trace['source']==sha(path('受力全窗'))and trace['grade_preserved']and not trace['full_score']
        assert trace['recorder']==sha(HERE/'窗内细化.py')
        assert trace['levels']==[r['factor']for r in trace['sequence']]==([1,2,4,8,16,32]if span else [1,2,4,8,16,32,64])
        highest=max(m['windows'][str(span)]['N'] for m in peaks['all'])
        assert abs(max(trace['sequence'][0]['window_N'][str(span)])-highest)<2e-5
    return z['mechanical_observation']and obj('离手保持')['observed']

def main(v,job='all',tag=None):
    s,r=same(v,job!='inputs')
    print(v,'fresh starts',len(r['data']),'parameter sets',r['profiles'],'motion tables',r['plans'],'control library',
          next(x for k,x in s['candidate']['native'].items()if k.startswith('continuous-'))[:16])
    if job=='inputs':return
    assert job in ('all','one','primary')
    cases=[]
    for a in r['data']:
        if tag and tag!=a['name']:continue
        cases.append(audit_case(v,a,job!='primary'))
    assert len(cases)==(1 if tag else 5)
    if job=='all':
        print('observed mechanical assembly including release and 60 s:',sum(cases),'/',len(cases))
        print('Full electrical score and physical-sample validation are not claimed.')
    return cases
if __name__=='__main__':
    assert __debug__;main(*sys.argv[1:])
