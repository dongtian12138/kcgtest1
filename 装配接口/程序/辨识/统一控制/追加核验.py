"""Portable integrity and consistency checks for extra V10 diagnostics.
Only the five tray starts count. No post hoc experiment is regraded."""
from pathlib import Path
import sys,math,csv
from 比对实参 import report,read,sha
from 同一控制核验 import audit
here=Path(__file__).resolve().parent;v=report/'V10';ground=v/'地面'
def one(tag):
    def result(k):return ground/k/(tag+'.json')
    s=result('整程');job=read(s);ledger=read(result('开手逐次'))
    assert ledger['source']==sha(s)
    assert not job['passed']and not job['pin_pairs']
    rows=read(result('跨抓进给'));angles=read(result('反向运动'))
    assert rows['program']==sha(here/'跨抓进给对照.py')and rows['receipt']==angles['evidence']==sha(s)
    assert angles['code']==sha(here/'带载反转.py') and angles['earlier_result']==job['receipt']['trial_result']
    m=rows['motion'];n=angles['segments'];assert len(m)==len(n)==job['turns']
    assert [a['action']for a in n]==[b['index']for b in m]
    assert all(abs(a['ring_socket_mm']-a['body_socket_mm']-a['ring_body_axial_mm'])<1e-7 for a in n)
    assert angles['loaded_reverse_command']==[b['index']for b in m if b['command_deg']<0]
    assert angles['loaded_reverse_command']==([58]if tag=='A_L13'else [])
    assert rows['possible_missed_feed_at']==([160,175,190,205,220]if tag=='A_L13'else [])
    p=read(result('复探做功'));assert p['source']==sha(s) and p['code']==sha(here/'腕与环做功.py')
    assert not p['skipped_active']
    observations={x['open']:x for x in ledger['openings']}
    for x,r in zip(p['probes'],[u for u in job['reserve']if u['active']=='1'],strict=True):
        assert x['probe']==int(r['index'])and x['turn']==int(r['turn']) and x['open']==x['turn']+5
        assert math.isclose(x['wrist_E_J'],float(r['net_work_J']),abs_tol=1e-12)
        assert abs(x['ring_E_J'])<=x['sum_abs_ring_E_J']+1e-12
        assert x['open_range_N'][0]==observations[x['open']]['step_load_N_min']
        assert x['work_pass']==observations[x['open']]['work']
        assert x['one_count_sensitivity'][1]['work_test']==x['work_pass']
        assert x['last_step']-x['first_step']==32*(x['packets']-1)
    assert p['work_flips']==([330]if tag=='A_L17'else [])
    scan=read(result('双相机覆盖'))
    assert scan['trial']==sha(s)and scan['code']==sha(here/'双相机覆盖.py')
    assert {a['open']for a in scan['checks']}=={j for j,x in observations.items()if x['pictures']!=-2}
    for a in scan['checks']:
        assert a['compatible']==bool(observations[a['open']]['pictures'])
        for data in a['views'].values():
            if data['counts']is not None:assert sum(c>=scan['min_points']for c in data['counts'])==data['sectors']
    if tag in ('A_L13','A_L17'):
        reject=read(result('核验拒绝'));assert not reject['accepted'] and reject['receipt']==sha(s)
        assert job['grade']=='STOP_UNRESOLVED'and job['native_rc']!=0 and not job['native_ok']
        last=ledger['openings'][-1];assert not ledger['mechanical']and not last['permitted']and last['contact_all_open']and last['hand_free_all_open']
        assert last['alarm']==(tag=='A_L13')and last['pictures']==(1 if tag=='A_L13'else 0)
        assert not job.get('actual_retreat_mm') and not result('离手保持').exists()
        peak=read(result('中止段峰窗'));assert peak['source']==sha(s) and not peak['scored']
        assert peak['software']==sha(here/('反转后核峰.py' if tag=='A_L13'else '中止段核峰.py'))
        assert [x['factor']for x in peak['results']]==[1,2,4,8,16,32,64]
        assert abs(max(job['forces']['峰N'])-max(peak['results'][0]['peak_N']))<1.e-5
        assert peak['turn']==(133 if tag=='A_L13'else 328)
    else:
        assert job['mechanical_observation']and read(result('离手保持'))['observed']
        assert job['grade']=='INCOMPLETE' and {k for k,a in job['checks'].items()if not a}=={'pins_and_threads_retained'}
    print(tag,len(m),'driven turns',len(p['probes']),'observed pulses',len(scan['checks']),'image pairs')
def extra():
    home=v/'独立起步'
    def path(name):return home/('A_L13_'+name+'.json')
    def a(name):return read(path(name))
    assert a('时序前缀')['registered']==sha(path('时序登记'))and len(a('时序前缀')['record'])==8
    assert a('时序结果')['source']==sha(path('时序前缀')) and not a('时序结果')['counts_for_success']
    assert a('负载登记')['previous']==sha(path('时序结果'))and a('负载对照')['registered']==sha(path('负载登记'))
    assert a('交叉登记')['source']==sha(path('负载登记'))and a('交叉结果')['registration']==sha(path('交叉登记'))
    grid=list(a('交叉结果')['records'].values())
    assert {(x['thrust_N'],x['gain'])for x in grid}=={(u,w)for u in [3.,12.]for w in [.04,.06]}
    assert len({r['first_mm']for r in grid})==1 and not a('交叉结果')['scored']
    assert a('脱卡几何')['surface']==a('起牙干涉')['surface']==a('分离方向')['geometry']
    assert a('几何释放')['evidence']==sha(path('起牙干涉'))
    assert a('分离方向')['reference']==sha(path('脱卡步长'))and not a('分离方向')['scored']
    b=a('脱卡步长');assert b['code']==sha(here/'脱卡步长.py') and len(b['verified'])==5 and b['n']==107809
    assert b['prior_reverse']==[58]
    for k in [32,384]:
        g=[r for r in a('分离方向')['records']if r['pre_steps']==k]
        assert [r['factor']for r in g]==[1,2,4,8,16]
        assert [r['factor']for r in g if r['first_zero']is not None]==([1,2]if k==32 else [1])
        for r in g:
            if r['first_zero']is None:continue
            before,after=r['transition']
            assert before['oblique_um'][0]>before['radial_um'][1] and after['radial_um'][0]>after['oblique_um'][1]
    def file17(k):return home/('A_L17_'+k+'.json')
    view=ground/'固定视线/A_L17.json'
    assert read(view)['source']==sha(here/'视线遮挡复查.py')
    assert read(view)['original']==sha(ground/'双相机覆盖/A_L17.json')
    for r in read(view)['samples']:
        assert not any(r['depth_differences'].values())and r['accepted_counts_identical']
        assert r['tests']['original']['sectors']==6 and r['tests']['omit_hand.f1Link2']['sectors']==11
        assert sum(r['first_visible'].values())==r['projected_annulus_pixels']
    for r in read(file17('降载对照'))['observations']:
        assert r['measured_drop_N']>r['nominal_force_band_N'] and len(r['source_check'])==8
    assert read(file17('降载对照'))['registered']==sha(file17('降载登记'))
    h=read(file17('回中登记'));b=read(file17('回中对照'));c=read(file17('回中手线'))
    assert h['optical_screen']==sha(view) and h['physical']==sha(ground/'整程/A_L17.json')
    assert b['plan']==sha(file17('回中登记')) and c['evidence']==sha(file17('回中对照'))
    assert not b['scored'] and not b['whole_trial']and len(b['clocks'])==8 and all(r['wait_total_same']for r in b['clocks'].values())
    for k,r in b['records'].items():
        assert r['hand_steps']==r['hand_flange_steps']==r['hand_wire_bytes']==0 and r['min_stop_N']>0
        assert (r['gap']['reacquire']=='1')==r['compatible']==(k=='center')and r['regrasp']['release']=='0'
        assert c['records'][k]['all_positive'] and len(c['records'][k]['per_link'])==13
    print('Static geometry, contact step refinement and unscored paired controls verified')
if __name__=='__main__':
    assert __debug__
    if '--diagnostics-only'not in sys.argv:audit('V10',True,True)
    for tag in ('A_L01','A_L05','A_L09','A_L13','A_L17'):one(tag)
    extra()
