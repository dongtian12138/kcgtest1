"""Portable, read-only audit for the sequential candidates. No simulator
installation, private trajectories or local model files are required.
This checks evidence consistency, not a replacement for hardware tests."""
from pathlib import Path
import json,hashlib,sys,copy,math
from 比对实参 import sha,read,canonical,report,CONTROL,EXTERNAL
from 同版离线复核 import online,selection,require
from 顺序票据 import trace,tests
here=Path(__file__).resolve().parent
def against_reference(v,s,a,r):
    m=s['candidate'];tag=a['name']
    require(r['tag']==tag and a['scene']==r['case'],'wrong challenge')
    require(a['fresh'] and a['harness']==r['wire'] and a['sub']==4,'start')
    require(a['cell']==r['task'] and a['extra']==r['extra'],'different task')
    require(a['controller']==s['expanded'] and a['program']==m['source'],'wrong executable input')
    conf=read(report/v/'动作参数'/(s['expanded']+'.json'))
    require(canonical(conf)==s['expanded']and canonical(conf['turn'])==a['turn']and canonical(conf['seek'])==a['search'],'changed movement')
    require(set(a['actual'])==CONTROL and all(conf[k.split('.')[0]][k.split('.')[1]]==d for k,d in a['actual'].items()),'motion')
    require({n+'.'+k:d for n,block in s['parameters'].items()for k,d in block.items()}==a['actual'],'fixed')
    b=m['components']
    for name,attr in [('finish/continuous.cpp','assembly'),('control/load_guard.hpp','guard'),('finish/plant.hpp','physical'),
              ('twin/sensor.py','sensors'),('finish/evaluate.py','grade'),('model_provenance.json','model')]:
        require(a[attr]==b[name],name)
    receipt=report/v/(tag+'_登记.json');x=read(receipt)
    require(sha(receipt)==a['launch'] and x['from_tray']and x['lock']==sha(report/v/'统一登记.json'),'lock')
    require(x['case']==a['scene'] and x['tag']==tag and x['motion']==s['common_toml'] and x['build']==m['build'],'one setup')
    require(x['profile']==r['toml'] and x['task']==r['task'],'external file')
    if 'route'in a:
        turn=a['route'];width=r['task']['half_arc_deg'];angle=turn['selected']
        require(turn['interval']==[angle-width,angle+width]and turn['width']==2*width,'sweep')
        require(angle==0. or width==180. and 0.<=angle<=a['actual']['seek.axis_shift_deg'],'missing coverage')
        require(turn['path_checks']>0 and turn['preflight_margin']>=.5,'kinematics')
        require(turn['scan_cable_need']<=a['cell']['cable_turn_deg']+1.e-7,'exceeds allocation')
    if 'plan'in a:
        q=a['plan']
        require([q['compiled']]==[h for k,h in m['native'].items()if k.startswith('continuous-')],'binary')
        require(q['actions']==s['actions'] and q['n']==489 and q['span']==conf['turn']['span'] and q['strokes']==conf['turn']['steps'],'plan')
def audit(v,strict=True,require_extra=False):
    top=report/v;f=top/'统一登记.json';s=read(f);log=read(top/'实参.json')
    assert s['version']==log['version']==v and log['registration']==sha(f)
    assert all(sha(here/k)==h for k,h in s['generator'].items())
    assert log['observer']==sha(here/'顺序实参.py')
    assert s['candidate']['files']==155 and len(s['candidate']['native'])==6
    assert s['parent']==sha(report/'V8/统一登记.json')and s['order']==sha(report/'追加顺序.json')
    ref=read(report/'V8/统一登记.json');base=read(report/'V8/实参.json')['data']
    assert ref['expanded']==s['expanded']==base[0]['controller']
    assert s['actions']==base[0]['plan']['actions']and s['common_toml']==ref['common_toml']
    for k,x in ref['v8']['components'].items():
        if k in s['changes']:continue
        assert s['candidate']['components'][k]==x,k
    if v=='V10':
        g=report/'V9/统一登记.json';prior=read(g)
        assert s['derived_from']==sha(g)and s['change_from_previous']==['finish/cable_view.py']
        assert s['cases']==prior['cases']and s['expanded']==prior['expanded']
        assert set(s['candidate']['native'].values())==set(prior['candidate']['native'].values())
        for tag,signature in s['earlier_optical_check'].items():
            assert signature==sha(report/'扇区检验'/(tag+'.json'))
    assert log['same_control']and log['profiles']==1 and log['all_started']
    assert all(set(t)<=EXTERNAL for t in log['observed_delta'].values())
    assert log['plans']==len({x['plan']['actions']for x in log['data']if 'plan'in x})
    jobs={i['tag']:i for i in s['cases']};assert len(jobs)==len(s['cases'])==5
    rows=log['data'];actual=[t['name']for t in rows]
    assert actual==list(jobs)[:len(actual)]and set(actual[:3])=={'A_L01','A_L05','A_L09'}
    for x in read(report/'追加顺序.json')['order']:
        y=jobs[x['tag']];assert y['case']==x['key']and y['profile']==x['input'] and y['task']==x['cell']and y['extra']
    for y in base:
        t=next(x for x in rows if x['name']==y['name'])
        for k in ['guard','grade','physical','harness','model','sensors','cell','handwire','controller','actual']:
            assert t[k]==y[k],(k,y['name'])
        for k in ['raw','pose']:
            if t.get('pickup')and y.get('pickup'):assert t['pickup'][k]==y['pickup'][k]
        if t.get('route'):assert t['route']['packets']==y['route']['packets']
    assert all(len({x[k]for x in rows})==1 for k in ['controller','machine','program','model','assembly','guard','grade','physical','sensors','harness','handwire'])
    results=[]
    for a in rows:
        tag=a['name'];r=jobs[tag];p=top/'地面/整程'/(tag+'.json')
        against_reference(v,s,a,r)
        if strict:
            assert read(top/'装载实测'/(tag+'.json'))==a
            online(v,a,True)
        elif not p.exists():continue
        z=read(p)
        if v=='V10':assert z['receipt']['version_audit']==sha(here/'扇区核查.py')
        assert z['script']==sha(here/'顺序核查.py') and z['ordered_reader']==sha(here/'顺序票据.py')
        assert z['receipt']['control_lock']==sha(f) and z['receipt']['registered_motion']==s['expanded']
        assert z['base_reader']==sha(here.parent/'复握/整程存证.py')
        assert z['grade']==z['receipt']['score']and not z['passed']and z['pin_pairs']==0
        if z.get('regrasp'):
            trail=trace(z['regrasp'],z['gap']);assert z['witness_epochs']==trail
            assert all(q['opposite']=='0'for q in z['pair'])
            if z['mechanical_observation']:
                assert trail['permitted'] and z['witness_order']=='acceptance_then_measured_work'
        hold=top/'地面/离手保持'/(tag+'.json')
        ok=bool(z['mechanical_observation']and hold.exists()and read(hold)['observed'])
        if a['extra']:assert len(results)>=3 and all(g['held'] for g in results[:3])
        if strict:
            q=read(top/'地面/指令与驱动'/(tag+'.json'))
            assert q['program']==sha(here/'指令与驱动.py')and q['trial']==z['receipt']['trial_manifest']
            if ok:assert q['wire']['remaining_deg']>=0.
        results.append(dict(tag=tag,held=ok,extra=a['extra']))
    if strict and all(g['held']for g in results[:3])and require_extra:assert len(results)==5
    trial=rows[0]
    for action in ['target','case','scene','cell','assembly','model','plan','input']:
        u=copy.deepcopy(trial)
        if action=='cell':u['cell']['cable_turn_deg']+=1.
        elif action=='case':u['name']='A_L77'
        elif action=='target':u['actual']['seek.close_preset']+=1.e-6
        elif action=='input':u['fresh']=False
        elif action=='plan':
            if 'plan'not in u:continue
            u['plan']['actions']='x'
        else:u[action]='x'
        try:against_reference(v,s,u,jobs[trial['name']])
        except ValueError:continue
        raise AssertionError('accepted altered field '+action)
    print(v,'started',len(rows),'profiles',log['profiles'],'tables',log['plans'],'primary held',sum(x['held']for x in results if not x['extra']),'extra held',sum(x['held']for x in results if x['extra']))
if __name__=='__main__':
    if not __debug__:raise SystemExit('assertions required')
    tests();audit(sys.argv[1],strict='--in-progress'not in sys.argv,require_extra='--include-extra'in sys.argv)
