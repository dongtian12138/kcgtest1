"""Read-only consistency test of the failed and renewed decisions. No MJ,
CAD assets or dynamic replay required. Test archive digests and derived
summaries independently of the permits issued inside the controller."""
from pathlib import Path
from collections import Counter
import csv,hashlib,json,math
from 复证票据 import trace,tests
from 双侧余隙 import test
here=Path(__file__).resolve().parent;v=here.parents[2]/'验证/换抓';u=v/'余隙'
def load(p):return json.loads(p.read_text())
def h(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def chk(p,**kw):
    a=load(p)
    for k,f in kw.items():
        assert a[k]==h(f),(p,k,f)
    return a
def optics():
    rule=here/'双侧余隙.py'
    first=chk(u/'只读复核.json',code=rule,history=v/'光学/M2正例.json')
    assert not first['scored']and len(first['previous'])==32
    for a,b in zip(first['previous'],load(v/'光学/M2正例.json')['records'],strict=True):
        assert a['id']==b['number']and test(b['inspection'],a['step'])==(a['old'],a['visible'],a['updated'])
    assert sum(x['old']for x in first['previous'])==18 and all(x['old']==x['updated']for x in first['previous'])
    for x in first['current']:
        name=x['tag'];dst=v/x['variant'];f=dst/'光学'/(name+'_full.json');q=dst/'地面/整程'/(name+'.json')
        assert x['reading']==h(f)and x['motion']==h(q)
        assert test(load(f)['sensors'],.1)==(x['old'],x['visible'],x['updated'])
        assert x['physical']==load(q)['mechanical_observation']
    a=chk(u/'同一姿态.json',program=here/'间隙分辨力.py',comparator=rule,table=u/'同一姿态.csv')
    assert a['static_only']and not a['physical_replay'] and not a['scored']
    for t in a['texture'].values():assert t['total']==t['same']and not t['different']
    counter=Counter();n=0
    def compare(g,old,pos,now,measure):
        nonlocal n
        assert bool(pos)==(min(measure)>.1)
        assert bool(now)==(bool(old)and not pos)
        if g<=0 and g>=-.01:assert not pos
        if .15<g<.16 or g>=.2:assert not now
        n+=1;counter[round(g,6)]+=int(pos)
    with (u/'同一姿态.csv').open()as f:rows=list(csv.DictReader(f))
    for x in rows:compare(float(x['gap_mm']),int(x['earlier']),int(x['clear']),int(x['updated']),list(map(float,[x['wrist_mm'],x['fixed_mm']])))
    for label in ['A_L01','A_L05']:
        r=chk(u/(label+'_受载姿态.json'),code=here/'双视角冷复核.py',renderer=here/'间隙分辨力.py',rule=rule)
        assert r['static_only']and not r['scored']
        assert all(t['different']==0 for t in r['matched_depth'].values())
        for s in r['observations']:
            assert len(s['observations'])==s['count']==24
            assert sum(x['clear']for x in s['observations'])==s['clear']
            for y in s['observations']:compare(s['gap_mm'],y['old'],y['clear'],y['new'],y['min_pair'])
    assert n==552 and counter[.1]==3 and counter[.15]==54
    print('冻结姿态读数',n,'0.10 mm',counter[.1],'0.15 mm',counter[.15])
def grip():
    tests()
    chk(u/'试验登记.json',code=here/'重新取证.py',preceding=u/'只读复核.json')
    a=chk(u/'前序一致.json',code=here/'余隙前缀.py',plan=u/'试验登记.json',failed=v/'定心验证/地面/整程/A_L09.json')
    assert not a['scored']and a['steps']==75899 and len(a['streams'])==8 and len(a['photographs'])==6
    assert all(x['source']==x['copy']for x in a['streams'].values())
    assert a['decision_before']['release']=='1'and a['decision_after']['release']=='0'
    assert a['gate']['reacquire']==a['gate']['clear']=='1'
    r=chk(u/'唇口记忆.json',script=here/'唇口记忆.py')
    assert not r['unauthorized_reset_required']and r['earlier_state_equal']and r['count']==128
    assert r['before_223']['top']<r['shoulder']and r['intervention_to_253']['top']<r['shoulder']
    q=chk(u/'候选收尾.json',intervention=u/'前序一致.json',program=here/'余隙收尾.py',guard=here/'双侧余隙.py')
    assert not q['scored']and not q['from_tray']and q['permitted']and not q['release_verified']
    assert not q['hold']['observation']and q['hold']['max_stop_N']==0 and q['hold']['bottom_gap_mm']>0.
    chk(u/'低载登记.json',code=here/'低载复证.py');chk(u/'保持登记.json',candidate=here/'保持夹持.py')
    y=chk(u/'最后一抓.json',code=here/'末抓对照.py')
    chk(u/'牵引登记.json',version=here/'牵引分配.py',origin=u/'最后一抓.json')
    t=chk(u/'牵引复核.json',code=here/'末抓牵引.py',prior=u/'最后一抓.json',registration=u/'牵引登记.json',analysis=here/'末抓对照.py')
    assert not any(x['tray']or x['scored']for x in (y,t))and t['through']==y['through_coast']==19443
    assert t['prefix']['trace.csv.guard']['common_input'] and t['prefix']['trace.csv.guard']['first_action']==255
    assert all(a['shared']>=t['through']for a in t['prefix'].values()if a['width']not in (78,14))
    rows=y['records']+[t['record']]
    assert len({x['station']for x in rows})==1 and rows[0]['station']==y['same_start']
    for x,clear,work,stop in zip(rows,[True,False,False,True],[True,False,False,True],[False,True,True,True],strict=True):
        assert (x['first_open']['release']=='1')==clear and x['first_open']['open']=='258'
        assert (x['stages']['258']['stop_min_N']>0.)==stop and (x['first_open']['work']=='1')==work
        assert not x['alarms'] and x['mechanical']==(stop and clear)
        s=x['pulse']
        assert (float(s['drive_Nm'])>.565 and float(s['net_work_J'])>.565*math.radians(float(s['arm_roll_deg'])+.20))==work
        if clear:assert x['held']['observation']==stop and x['held']['samples']==23040
    assert t['released'] and t['record']['held']['min_thread_N']>0 and t['record']['held']['min_stop_N']>0
    print('同起点四支的局部撤离承载',[x['mechanical'] for x in rows])
def next_grip():
    p=v/'对槽'
    chk(p/'再握槽位.json',code=here/'第二槽位.py',fit=here/'腕机估角.py')
    chk(p/'再握登记.json',evidence=p/'再握槽位.json',implementation=here/'可见间隙再握.py')
    q=chk(p/'再握对照.json',code=here/'再握验收.py',inputs=p/'再握登记.json',latch=here/'整段复核.py')
    assert len(q['streams'])==8 and not q['scored']and q['common_steps']==75483
    assert all(x['release']=='0'for x in q['permissions'])and len(q['permissions'])==2
    assert not q['alarm']and q['final_mm']<15.0114 and abs(q['final_mm']-q['initial_mm']-q['added_depth_mm'])<1.e-8
def evidence():
    z=v/'联试验证'
    a=chk(z/'A_L09_登记.json',previous_physical=u/'牵引复核.json',veto=here/'双侧余隙.py',program=here/'全程复证.py')
    assert a['from_tray']and not a['same_trial_states_used']
    goal=z/'地面/整程/A_L09.json'
    if not goal.exists():return
    r=load(goal);assert r['native_ok'] and not r['part_of_registered_L_score']and r['mission']==a['control']and r['controller']==a['force']
    if r.get('gap'):
        t=trace(r['regrasp'],r['gap'])
        assert json.loads(json.dumps(t))==r['witness_epochs']
    p=z/'同来料/A_L09.json'
    if not p.exists():return
    data=chk(p,script=here/'复证同来料.py',trial=goal,registration=z/'A_L09_登记.json',prior=v/'定心验证/地面/整程/A_L09.json')
    assert data['no_concatenation']and not data['scored']and data['early']['no_state_reuse']
    for span in data['comparison'].values():
        assert span['steps']==span['exclusive']-span['offset'] and len(span['streams'])==8
        assert all(x['equal']==(x['sha']==x['reference']) for x in span['streams'].values())
    if data['all_physical_equal']:
        assert all(x['equal']for s in data['comparison'].values()for x in s['streams'].values())
        assert all(x['same_members']and x['evidence_match']for x in data['photos'].values())
        assert data['comparison']['load']['exclusive']==r['receipt']['late']
if __name__=='__main__':
    assert __debug__;optics();grip();next_grip();evidence()
