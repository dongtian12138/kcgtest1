"""Audit only the published experiment and predeclared input signatures.
Requires the standard library. Re-execution of the native plant and camera
requires the original local project, assets and hardware-specific libraries.
"""
import csv,copy,math,sys,json
from pathlib import Path
from 停止旁证 import usable_for_diagnosis
from 比对实参 import sha,read,canonical,report,CONTROL,EXTERNAL
here=Path(__file__).resolve().parent
def require(v,label):
    if not v:raise ValueError(label)
def registered(v):
    folder=report/v;f=folder/'统一登记.json';a=read(f);b=read(folder/'实参.json')
    assert b['registration']==sha(f)and a['cases']and b['observer']==sha(here/'比对实参.py')
    assert b['all_started'] and b['version']==v
    if v=='V7':
        assert a['runner']==sha(here.parent/'复握/全程复证.py')
        assert a['declared_source']==sha(here/'封版.py')
    elif v=='V8':
        assert a['launcher']==sha(here/'同参入口.py')
        assert a['parent']==sha(report/'V7/统一登记.json')
        assert a['changes']==['run.py','challenge/study.py']
    locked=a[v.lower()];assert locked['files']==155
    assert len(a['cases'])==len(b['data'])==3
    return a,b
def profile(s,frame,entry,version):
    require(s['name']==entry['tag'] and s['scene']==entry['case'],'lookup')
    require(s['fresh']and s['sub']==4 and s['harness']==entry['wire'],'scene')
    settings=read(report/version/'动作参数'/(s['controller']+'.json'))
    require(canonical(settings)==s['controller']and canonical(settings['turn'])==s['turn'] and canonical(settings['seek'])==s['search'],'parameter signature')
    require(set(s['actual'])==CONTROL and all(settings[key.split('.')[0]][key.split('.')[1]]==x for key,x in s['actual'].items()),'seven effective fields')
    require(s['program']==frame[version.lower()]['source'],'source')
    if version=='V8':
        require(s['controller']==frame['expanded'],'common movement')
        require(s['cell']==entry['task'],'fixture')
        require({b+'.'+k:z for b,h in frame['parameters'].items()for k,z in h.items()}==s['actual'],'unified values')
    else:
        require(canonical(dict(settings,cell=s['cell']))==entry['conditions'],'historical settings')
    if 'route'in s:
        t=s['route'];c=s['cell'];h=c['half_arc_deg']
        require(t['initial']==s['actual']['seek.axis_shift_deg'],'shift')
        require(t['interval']==[t['selected']-h,t['selected']+h]and t['width']==2*h,'arc clipped')
        require(h==180. or t['selected']==0.,'uncovered direction')
        require(t['scan_cable_need']<=c['cable_turn_deg']+1.e-7 and t['preflight_margin']>=.5,'route not certified')
        require(t['path_checks']>0,'no screen')
    if 'plan'in s:
        p=s['plan'];require(p['compiled']in list(frame[version.lower()]['native'].values()),'runtime')
        require(p['strokes']==settings['turn']['steps']and p['span']==settings['turn']['span'],'actuator table')
def selection(v,strict):
    source,data=registered(v);folder=report/v
    items={k['tag']:k for k in source['cases']}
    assert set(items)=={'A_L01','A_L05','A_L09'}and len(set(item['name']for item in data['data']))==3
    rows=data['data']
    for x in rows:
        profile(x,source,items[x['name']],v)
        f=folder/(x['name']+'_登记.json');g=read(f)
        assert g['from_tray']and g['case']==x['scene']and g['build']==source[v.lower()]['build']
        if v=='V8':assert g['motion']==source['common_toml'] and g['lock']==sha(folder/'统一登记.json')
        else:assert not g['same_trial_states_used']and g['control']==x['assembly']and g['force']==x['guard']
        if strict:assert 'plan'in x
    assert all(len({x[k]for x in rows})==1 for k in ['program','machine','model','assembly','guard','grade','sensors','physical','harness','handwire'])
    n=len(set(x['controller']for x in rows));assert n==data['profiles']==(2 if v=='V7'else 1)
    plans={x['plan']['actions']for x in rows if 'plan'in x}
    assert len(plans)==data['plans']
    if strict:assert len(plans)==n
    if v=='V8':
        assert data['same_control'] and all(set(z)<=EXTERNAL for z in data['observed_delta'].values())
        trial=rows[0]
        # Expected rejection of counterfeit evidence. No actuator commands
        # are sent, and no recorded observation is modified.
        for how in ['tag','travel','grip','weight','route']:
            if how=='route'and 'route'not in trial:continue
            fake=copy.deepcopy(trial)
            if how=='tag':fake['name']='A_L99'
            if how=='travel':fake['cell']['cable_turn_deg']+=1
            if how=='grip':fake['actual']['seek.close_preset']+=1.e-4
            if how=='weight':fake['actual']['turn.steps']-=1
            if how=='route':fake['route']['interval'][1]-=1.
            try:profile(fake,source,items[trial['name']],v)
            except ValueError:continue
            raise AssertionError('unexpected acceptance: '+how)
    return rows
def online(v,y,strict):
    o=report/v/'地面';tag=y['name'];name=tag+'.json';p=o/'整程'/name
    if not p.is_file():
        if strict:raise AssertionError('missing trial '+tag)
        return
    a=read(p);b=a['receipt']
    assert b['current_input']==y['input']
    if 'native_rc'in b:assert b['native_rc']==0
    usable_for_diagnosis(o,a)
    assert a['grade']==b['score']
    assert a['mission']==y['assembly']==b['driver']and a['controller']==y['guard']==b['controller']
    assert a['model']==y['model']and a['evaluator']==y['grade']
    assert b['matching_scene']and b['matching_settings']and b['matching_harness']and not b['matching_control']
    assert b['original_hz']==[1920,7680]and b['frame_rate']==240 and a['original_evaluator_unchanged']
    assert a['steps']==b['raw_steps']==sum(s['steps']for s in a['simultaneous'])
    assert a['pin_pairs']==0 and not a['passed'] and not a['part_of_registered_L_score']
    if v=='V8':
        assert b['registered_motion']==y['controller'] and b['matching_original_cell']
        assert b['audit']==sha(here/'同参核查.py')and b['settings_basis']=='V8 preregistration'
        assert set(b['compiled_binaries']['current'].values())==set(b['compiled_binaries']['catalog_at_registration'].values())
    if a['mechanical_observation']:
        assert a['grade']=='INCOMPLETE'and [k for k,u in a['checks'].items()if not u]==['pins_and_threads_retained']
        h=a['force_check'];assert min(h['stop_min_N'],h['thread_min_N'],h['seal_min_N'])>0 and h['window']['samples']==23040
        assert not a['hold']['hand_contact_steps'] and a['actual_retreat_mm']>0 and not a['cable_ledger']['events']
    if not strict:return
    z=read(o/'末端'/name);assert z['evidence']==sha(p)and z['trial']==b['trial_manifest']and z['controller']==y['controller']
    assert z['program']==sha(here/'整程旁证.py')
    if a['mechanical_observation']:
        q=read(o/'离手保持'/name)
        assert q['evidence']==b['trial_result'] and q['score_unchanged']==a['grade']and q['rows']==460800
        assert q['samples']==sha(o/'离手保持'/(tag+'.csv')) and len(q['streams'])==8 and all(r['matched']and r['sha']==r['source']for r in q['streams'].values())
        if q['observed']:
            assert q['windows'][-1]['supported'] and q['windows'][-1]['bad_steps']==0
            assert q['windows'][-1]['low_stop_N']>0. and q['windows'][-1]['low_thread_N']>0.
            assert not q['fixture_steps']and not q['hand_steps']and not q['wire_touches']
    for k in ('手臂安装','导帧','显示回读','腕座净空','全程止推','步末反力','逐帧指面')+(('瞬时失载',)if a['native_ok']else ('核验拒绝',)):
        f=o/k/name
        assert f.is_file(),f
    scene=read(o/'显示回读'/name);hand=read(o/'手臂安装'/name)
    assert scene['trial']==b['trial_manifest'] and scene['frames']==hand['frames']and hand['rigid_error_mm']<1.e-6
    assert read(o/'全程止推'/name)['records']==a['steps']==read(o/'逐帧指面'/name)['steps']
    print(v,tag,a['grade'],'mechanical',a['mechanical_observation'],'60s',a['mechanical_observation']and q['observed'],'peak',round(max(a['forces']['峰N']),3))
def main(strict):
    all_sets={}
    for version in ['V7','V8']:
        x=selection(version,strict);all_sets[version]=x
        print(version,'effective profiles',len({q['controller']for q in x}),'motion tables',len({q['plan']['actions']for q in x if 'plan'in q}))
        for y in x:online(version,y,strict)
    for a,b in zip(all_sets['V7'],all_sets['V8'],strict=True):
        assert a['name']==b['name'] and a['cell']==b['cell']
        for k in ['guard','assembly','grade','physical','harness','model','handwire','sensors']:assert a[k]==b[k]
        f=report/'同来料'/(a['name']+'.json')
        z=read(f);assert z['records']==[a['input'],b['input']]and z['controller_files']==['challenge/study.py','run.py']
        assert z['code']==sha(here/'两版实测.py')and z['steps']>0
        assert set(z['difference'])<=CONTROL and len(z['difference'])in [0,7]
        if 'pickup'in a:
            for k in ['raw','pose']:assert a['pickup'][k]==b['pickup'][k]
        if strict:
            if not z['difference']:
                assert z['recorded']['actions']['equal'] and z['recorded']['samples']['equal']
                assert a['plan']['actions']==b['plan']['actions']
            else:assert z['recorded']['actions']['same_input_through_command']
    print('checked','closed trials'if strict else 'registration and available records')
if __name__=='__main__':
    if not __debug__:raise SystemExit('verification requires assertions')
    main('--in-progress'not in sys.argv)
