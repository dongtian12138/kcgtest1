"""Read-only cross-checks for same-input controller comparisons and camera
reprojection. No third-party libraries or raw geometry files required."""
from pathlib import Path
import json,csv,math,hashlib
here=Path(__file__).resolve().parent;v=here.parents[2]/'验证/换抓'
def read(f):return json.loads(f.read_text())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def released():
    for base in ('地面','提前验证/地面','静置验证/地面','定心验证/地面'):
        f=v/base
        for p in (f/'离手转角').glob('*.json'):
            a=read(p);ref=f/'离手保持'/p.name;b=read(ref)
            assert a['code']==sha(here/'离手转角.py')and a['evidence']==sha(ref)
            assert a['samples']==b['rows']==460800 and a['frame_z_error_mm']<1e-6 and a['frame_yaw_error_rad']<1e-7
            assert [(u['start_s'],u['end_s'])for u in a['intervals']]==[(0,3),(3,60),(0,60)]
            for u in a['intervals']:
                assert abs(u['ring_socket_deg']-u['body_socket_deg']-u['ring_body_deg'])<1e-8
            if b['observed']:
                assert b['hand_steps']==b['fixture_steps']==b['wire_touches']==0 and b['windows'][-1]['bad_steps']==0
                assert all(q['matched']and q['source']==q['sha']for q in b['streams'].values())
    s=v/'静置验证/地面';c=read(s/'撤手恢复核对.json')
    assert c['program']==sha(here/'脱手复验.py') and c['stage']==274 and c['affected_packets']==168
    assert c['observation']==sha(s/'离手保持/A_L01.json') and c['original_unaccepted'] and c['corrected_accepted']
    assert [k for k,q in c['channels'].items()if not q['identical']]==['trace.csv.guard']
    h=read(s/'离手保持/A_L01.json')
    assert h['program']==sha(here/'撤离状态恢复.py')and h['restoration']['engine']==sha(here/'离手保持.py')
    for k,q in c['channels'].items():assert q['corrected']==h['streams'][k]['full']
def controls():
    a=read(v/'轴助/同握轴助.json');p=read(v/'轴助/登记.json')
    assert not a['scored']and a['program']==sha(here/'轴助对照.py')and a['registration']==sha(v/'轴助/登记.json')
    x,y=a['tests']
    assert x['policy']==p['reference']and x['shared_steps']==y['shared_steps']==p['shared_min']
    assert y['policy']==dict(x['policy'],trial='shoulder21',press=21.)
    assert y['retained_mm']<x['retained_mm'] and not a['retain_for_review']
    assert len(x['ledger'])==8 and all(w['prefix']==y['ledger'][k]['prefix']for k,w in x['ledger'].items())
    for r in a['tests']:
        assert r['action_receipt']==sha(v/'动作'/('C_L01_'+r['distinct']+'.json'))
        for clock in ['torque_window','actual_turn','highest_effective_window']:
            q=r[clock]
            assert abs(q['normal_torque_Nm']+q['friction_torque_Nm']-q['torque_Nm'])<1e-8
            assert abs(q['torque_Nm']+q['ring_axial_N']*a['k']-q['equivalent_Nm'])<1e-7
    a=read(v/'腕柔/同起点偏载.json')
    assert a['program']==sha(here/'偏载实测.py')and a['registration']==sha(v/'腕柔/登记.json')
    assert a['control']==sha(here/'绕握面柔顺.py')and not a['scored']
    x,y=a['baseline'],a['proposed']
    assert x['from_mm']==y['from_mm'] and x['peak_stop_N']==y['peak_stop_N']==0.
    assert (y['retained_mm']>x['retained_mm']and not y['protections']and max(y['peak_by_finger_N'])<=max(x['peak_by_finger_N']))==a['passed_criterion']
    for p in sorted((v/'实握载荷').glob('*.json')):
        a=read(p)
        assert a['code']==sha(here/'实握余量.py')and a['table']==sha(p.with_suffix('.csv'))
        assert all(sha(here/k if (here/k).is_file()else here.parent/k)==x for k,x in a['methods'].items())
        with p.with_suffix('.csv').open()as f:rows=list(csv.DictReader(f))
        assert len(rows)==a['count']and sum(int(r['missing_pairs'])for r in rows)==a['missing']
        peak=[r for r in rows if int(r['peak_window']) and (int(r['rel'])-a['window_start'])%32==0]
        assert len(peak)==24
        for k,q in a['selected'].items():
            z=sorted(float(r[k])for r in peak if r.get(k))
            assert len(z)==q['n']
            if z:assert abs(.5*(z[(len(z)-1)//2]+z[len(z)//2])-q['q'][2])<1e-8
def camera():
    cases=sorted((v/'投影检查').glob('*.json'));assert len(cases)==7
    for p in cases:
        r=read(p);assert r['code']==sha(here/'试提点云.py')and r['generator']==sha(here/'端面投影.py')
        assert len(r['negative'])==10 and all(s['outcome']!='CONSISTENT'for s in r['negative'])
        for s in r['photos']:
            a,b=s['before'],s['after']
            assert a['z']==b['z'] and a['back']==b['back'] and b['hand_mad']==a['mad']
            assert b['mad']<=.45 and b['status']=='SEEN'
    a=read(v/'抓取对照/A_L09.json');assert a['code']==sha(here/'取件对照.py')
    assert [len(i['stages'])for i in a['common']]==[11,6]
    assert [len(i['images'])for i in a['common']]==[21,15]
    u=read(v/'静置验证/留出来料/A_L09.json')
    assert u['script']==sha(here/'保留来料.py')
    assert u['preceding']==sha(v/'静置验证/地面/整程/A_L01.json')
    for tag in ['A_L01','A_L09']:
        h=read(v/'静置验证/地面/整程'/(tag+'.json'))
        assert u['sequence']==h['mission'] and u['guard']==h['controller']and u['evaluator']==h['evaluator']
    for i,label in enumerate(['静置验证','投影验证','定心验证']):
        r=a['profiles'][i]
        if i:
            base=read(v/label/'A_L09_登记.json')
            assert base['old']==a['profiles'][i-1]['sensor']and base['new']==r['sensor']
            assert base['code']==sha(here/('投影整程.py'if i==1 else '定心整程.py'))
            assert base['controller']==u['sequence'] and base['evaluator']==u['evaluator']
        doc=v/label/'地面/整程/A_L09.json'
        if doc.exists():
            t=read(doc);assert t['mission']==u['sequence']and t['controller']==u['guard']and t['model']==u['model']
            if i:assert t['axial_dispersion']==r['sensor']
    for p in (v/'抓前定位').glob('*.json'):
        r=read(p);assert r['program']==sha(here/'抓前定位.py')
        for w in r['samples']:
            if not w['reason']:assert abs(math.dist(w['fit'],r['midpoint'])-w['error_mm'])<1e-8
    print('checked camera association and 70 offline negative inputs')
if __name__=='__main__':
    assert __debug__;released();controls();camera()
