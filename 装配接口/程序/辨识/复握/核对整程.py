"""Offline invariants for the published fresh runs. The original 128-site
result and a secondary mechanical observation are two different quantities.
The full-resolution streams are private and verified before this report.
"""
import sys,hashlib,json,math
from pathlib import Path
here=Path(__file__).resolve().parent;ev=here.parents[2]/'验证/换抓/地面'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def read(f):return json.loads(f.read_text())
def check(p):
    r=read(p);tag=p.stem;receipt=r['receipt'];proof=r['force_check'];f=lambda k:read(ev/k/p.name)
    assert tag==r['name']==receipt['tag'] and r['lab']=='地面'
    assert r['registration']==receipt['registered'] and r['model']==receipt['model']==receipt['model_sha']
    assert not (r['unchanged_L_controller'] or r['part_of_registered_L_score'] or receipt['matching_control'])
    assert all(receipt[k]for k in ('matching_harness','matching_scene','matching_settings'))
    assert receipt['registration_kind']=='regrasp' and receipt['matching_control']==False
    assert r['evaluator']==r['level_data']['evaluator'] and r['mission']!=r['level_data']['sequence']
    assert r['controller']!=r['level_data']['controller'] and r['steps']==receipt['raw_steps']
    assert r['native_ok']==(r['native_rc']==0)
    assert r['passed']==(r['native_ok'] and r['grade']=='SEATED_AND_LOADED')
    surf=receipt['surface_identity']
    assert set(surf['hand_surface_arrays'])<=set(surf['matched_arrays'])and len(surf['hand_surface_arrays'])==26
    assert not any(k.startswith('finger_')or k.startswith('link_')for k in surf['changed_connector_arrays'])
    assert sum(s['steps']for s in r['simultaneous'])==r['steps']
    for s in r['simultaneous']:
        assert sum(s['object_count_0_to_3'])==s['steps']
        for i,w in enumerate(s['peak_N']):
            assert abs(w-s['simultaneous_N'][i][i])<1.e-8 and w>=s['mean_peak_N']['100'][i]-1.e-6
    if r.get('ring_ledger'):
        q=r['ring_ledger'];assert sum(s['samples']for s in q if s['index']>=0)==receipt['late']
        assert all(sum(s['with_0_to_3_fingers'])==s['samples']for s in q)
    if 'gap'in r:
        from 复证票据 import trace
        u=trace(r['regrasp'],r['gap'])
        assert u['permitted']==r['witness_epochs']['permitted']
        assert u['canceled_at']==r['witness_epochs']['canceled_at']
        assert list(map(list,u['events']))==r['witness_epochs']['events']
    if r.get('hold'):
        a=proof['window']
        assert q[-1]['index']==-1 and q[-1]['samples']==a['samples']==r['hold']['steps']==23040
        assert abs(r['hold']['stop_normal_sum_N'][0]-a['min_stop_N'])<1.e-7
        assert abs(r['hold']['thread_normal_sum_N'][0]-a['min_thread_N'])<1.e-7
        assert r['hold']['pin_sites_in_loaded_groups_min']==a['pin_range'][0]
        assert r['departure'][0]['observed']=='CLEAR' and r['actual_retreat_mm']>0
        assert r['cameras']['report']==sha(ev.parent/'光学'/(tag+'_full.json'))
        assert sum(int(k['release'])for k in r['regrasp'])==1
        assert all(a['original']==b['current']for a,b in zip(r['regrasp'],r['qualification'],strict=True))
        if not r['pin_pairs']:assert a['pin_range']==[0,0] and not r['passed'] and not r['checks']['pins_and_threads_retained']
    if r['mechanical_observation']:
        assert a['observation'] and min(a['min_stop_N'],a['min_thread_N'],a['min_seal_N'])>0
        assert r['native_ok']and not r['cable_ledger']['events'] and not r['cable_ledger']['geometric_overlaps']
        assert not r['hold']['hand_contact_steps'] and q[-1]['with_0_to_3_fingers']==[23040,0,0,0]
        assert all(v for k,v in r['checks'].items()if k!='pins_and_threads_retained')
    if 'post_hoc_suffix'in r:
        x=r['post_hoc_suffix'];assert x['start']+x['steps']==receipt['late']
        assert x['all_equal']==all(z['sha']==z['reference']for z in x['channels'].values())
    g=f('导帧');a=f('显示回读');w=f('手臂安装')
    assert g['source']==r['animation_input']and g['proof']==sha(p)and g['payload']==w['source']==a['case']
    assert w['frames']==a['frames']==g['n']and w['rigid_error_mm']<1.e-6 and a['nodes']==33 and a['channels']==78
    assert a['trial']==receipt['trial_manifest']
    if (ev/'腕座净空'/p.name).exists():
        h=f('腕座净空')
        assert h['source']==receipt['trial_manifest'] and h['relative_dofs']==0
        if r['mechanical_observation']:assert not h['unresolved']
    for name in ('步末反力','全程止推','离手保持'):
        if not (ev/name/p.name).exists():continue
        x=f(name)
        if name=='步末反力':assert x['steps']==receipt['late'] and x['matching_steps'] and x['matching_pressure']
        if name=='全程止推':assert x['records']==r['steps'] and x['model']==r['model'] and not x['rescored']
        if name=='离手保持':
            assert x['evidence']==receipt['trial_result']and x['score_unchanged']==r['grade']
            assert x['rows']==460800 and x['samples']==sha(ev/name/(tag+'.csv'))
            assert all(w['matched']and w['sha']==w['source']for w in x['streams'].values())
            assert not x['observed']or x['windows'][-1]['supported']
    print(tag,r['grade'],r['mechanical_observation'],r['native_ok'],r['steps'],r['forces']['峰N'])
if __name__=='__main__':
    if not __debug__:raise SystemExit('assertions required')
    roots=[ev,ev.parent/'提前验证/地面',ev.parent/'静置验证/地面',ev.parent/'投影验证/地面',ev.parent/'定心验证/地面',ev.parent/'联试验证/地面'];count=0
    for ev in roots:
        for case in sorted((ev/'整程').glob('*.json')):
            if not(ev/'显示回读'/case.name).exists():raise ValueError('ground replay pending: '+case.name)
            check(case);count+=1
    assert count
