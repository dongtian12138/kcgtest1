"""Action-local telemetry from closed stand-alone diagnostics. Preserve
ungraded scope, parent, measured force and controller events. Never join
rows from separate interventions into a score or a cumulative trajectory."""
from 进度 import *
import csv
def derive(v,s):
    parent=D/v/s;pilot='/记录/' not in ('/'+s+'/') and not s.startswith('记录/')
    ref=O/v/(s+'.json') if pilot else O/v/s/'接触分解.json'
    r=read(ref)
    if pilot:
        a=read(parent/'登记.json');d=parent/'记录'
        assert a['scored']is False and (r.get('scored',r.get('score'))is False)
        assert not read(d/'run.json')['warnings']
        if 'entry'in r:
            assert a==r['entry']and r['receipt']==sha(d/'receipt.json')
        elif 'plan'in r:assert a==r['plan']and r['inputs']==sha(parent/'登记.json')
        else:assert r['registration']==sha(parent/'登记.json')
        t=a.get('case',a.get('trial'));program=a.get('program',a.get('assembly',{})).get('program')
        assert t and program
        actions=r['turns']if 'turns'in r else r['grips'];base=d/'trace.csv'
        key=sha(parent/'登记.json')
    else:
        t=Path(s).name;p,g,o=paths(v,t)
        core=read(o/'整程.json');key=sha(o/'登记.json')
        assert core['trial']==t and core['registered']==key
        actions=r['records'];base=p/'finish/trajectory.csv'
        program=spec(v)['assembly']['finish/continuous.cpp']
    events=lines(Path(str(base)+'.events'))
    guard=[int(e['index'])for e in events if int(e['event'])>0]
    force=lines(Path(str(base)+'.forces'))
    count={int(a['index']):int(a['steps'])for a in force}
    assert len(count)==len(force)
    assert all(x['index']in count and x['mode']in (5,6) for x in actions)
    return dict(version=v,name=t,folder=s,ungraded=pilot,registration=key,
                evidence=sha(ref),program=program,guards=guard,
                actions=[dict(action=a['index'],mode=a['mode'],duration=count[a['index']]/7680,
                     relative_deg=a['relative_deg'],axial_mm=a['advance_mm'],depth_mm=a['depth_mm'],
                     shoulder_peak_N=a['max_stop'],finger_peak_N=a['hand_peak_N'],finger_100ms_N=a['hand_100ms_N'],
                     effort_100ms_Nm=a['torque100_Nm'],guards=guard.count(a['index']))for a in actions])
def run(v,key,*sources):
    records=[derive(*s.split('/',1))for s in sources]
    q=O/v/(key+'.json');write(q,dict(scored=False,join=False,reader=sha(Path(__file__)),runs=records))
    with q.with_suffix('.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('来源,工况,版本目录,独立短段,动作,类型,相对转角_deg,本体进给_mm,段末深度_mm,最大止口反力_N,保护数,F1_N,F2_N,F3_N,F1百毫秒_N,F2百毫秒_N,F3百毫秒_N,三指同窗传矩_Nm'.split(','))
        for r in records:
            print(r['version'],r['name'],r['folder'].split('/')[-2],r['guards'])
            for a in r['actions']:
                j=a['action']
                if j<160:continue
                raw=[a[x] for x in ('relative_deg','axial_mm','depth_mm','shoulder_peak_N','guards')]+a['finger_peak_N']+a['finger_100ms_N']+[a['effort_100ms_Nm']]
                w.writerow([r['folder'],r['name'],r['version'],int(r['ungraded']),j,a['mode'],*[round(x,7) for x in raw]])
                if a['mode']==6 or a['guards']:
                    print(j,*(round(x,4) for x in [raw[1],raw[2],max(raw[5:8]),max(raw[8:11]),raw[-1]]))
if __name__=='__main__':assert __debug__;run(*sys.argv[1:])
