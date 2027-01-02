"""Trip, release, tare, then remeasure. Compare *the same complete*
pre-trip physical and sensor sequence, plus the first regrasp. Outputs
from the solver, force and motion ledgers are used only by this reader."""
from 进度 import *
from 试段 import control
from 封存 import sample
from 起点与独立整程 import controller_difference
def eligibility(v):
    menu=spec(v);guard=(cmodel(v)/'control/load_guard.hpp').read_text()
    key='finish/continuous.cpp';original=(cmodel(v)/key).read_text()
    assert 'off_crown=0.'in guard and guard.count('off_crown=1.')==1
    assert original.count('reg.reconfigure(')==1 and 'if(open_test && reg.active)'in original
    assert 'if(reg.quiet<20. || (reg.reconfigure(mark.advance) && !release.passed))'in original
    assert original.count('reg.off_crown=')==1
    passed=read(O/v/'统一实跑表.json')
    rows=[]
    for t in passed['main']:
        p,g,o=paths(v,t)
        result=read(o/'整程.json')
        assert result['controller']==menu['assembly'][key]and passed['runs'][t]['record']==sha(o/'整程.json')
        a=sample(v,t,'主试/finish/trajectory.csv.guard',78)
        assert len(a)==result['steps_7680']//32 and len(a)>0
        assert hashlib.sha256(memoryview(a)).hexdigest()==read(p/'manifest.json')['finish/trajectory.csv.guard']
        alarms=int(np.count_nonzero(a[:,71]>0))
        assert alarms==result['alarms']
        rows.append(dict(t=t,packets=len(a),trips=alarms,resets=int(np.count_nonzero(a[:,71]<0)),
                         active=int(np.count_nonzero(a[:,70])),record=sha(o/'整程.json')))
    write(O/v/'重握可达性.json',dict(v=v,scored=False,source=sha(Path(__file__)),primary=rows,
          header=menu['assembly']['control/load_guard.hpp'],control=menu['assembly'][key]))
    print('monitored',len(rows),'packets',sum(x['packets']for x in rows),'trips',sum(x['trips']for x in rows))

def view(v,t,mode,first=193,end=213):
    p,g,o=paths(v,t);home=O/v
    parent=read(o/'整程.json');label=f'{t}_{first}_{end}'
    key=Path('试段')/mode/label
    full=(home/key).with_suffix('.json');test=read(full);d=D/v/key/'记录'
    req=read(d.parent/'登记.json')
    assert not test['score'] and not req['from_tray']and not req['scored']
    assert req==test['plan'] and sha(d.parent/'登记.json')==test['inputs']==read(d/'receipt.json')['registration']
    program=spec(v)
    assert hashlib.sha256(control(v,mode).encode()).hexdigest()==req['program']['program']
    assert set(controller_difference(program,program['assembly'],req['program']))=={'finish/continuous.cpp'}
    assert all(sha(p/k)==h for k,h in req['inputs'].items())
    assert req['inputs'][f'finish/trajectory.csv.at_{first}']==read(p/'manifest.json')[f'finish/trajectory.csv.at_{first}']
    register=read(o/'登记.json')
    assert (p/'orbit.json').is_file()==(register['lab']=='轨道')
    assert parent['controller']==register['controller']and parent['alarms']>0
    def rows(root,name,suffix):return lines(root/(name+'.'+suffix))
    def selected(primary,suffix):
        return rows(p/'finish','trajectory.csv',suffix) if primary else rows(d,'trace.csv',suffix)
    old=selected(True,'events');new=selected(False,'events')
    trip=next(x for x in old if int(x['index'])==first and int(x['event'])>0)
    reset=next(x for x in old if int(x['step'])>int(trip['step']) and int(x['event'])<0)
    assert [trip,reset]==new[:2]and int(reset['quiet_ticks'])>=20
    first_affected=first+12
    datum=[]
    for primary in [True,False]:
        q=next(x for x in selected(primary,'datum')if int(x['index'])==first_affected)
        assert int(q['success']) and not int(q['reject'])
        datum.append(q)
    # At the end of probing, different operating heights can lead to
    # different commanded approaches. Compare only incoming observations.
    measured='reference observed advance delta axial_N minB_Nm spread_mm n peak_N'.split()
    assert all(datum[0][k]==datum[1][k]for k in measured)
    assert int(datum[0]['n'])>=60
    force=selected(True,'forces')
    begin=sum(int(x['steps'])for x in force if 0<=int(x['index'])<first_affected)
    span=begin-req['pre_steps']
    assert span>0 and int(reset['step'])<begin
    assert len(test['streams'])==6
    assert all(x['common']>=span//(32 if name in ('trace.csv.guard','trace.csv.sensing')else 1)-1
               for name,x in test['streams'].items())
    turn=first+15
    base=read(o/'接触分解.json')
    assert base['trial']==sha(p/'manifest.json')
    records={}
    for entry,cont in [('original',base['records']),('new',test['turns'])]:
        a=next(x for x in cont if int(x['index'])==turn)
        records[entry]={k:a[k] for k in ['index','depth_mm','advance_mm','relative_deg','max_stop','min_pins',
                  'hand_peak_N','hand_100ms_N','over30_ms','torque100_Nm','normal','friction','fixture_samples','contact_F123']}
    screen=home/'分段余量'/('-'.join(key.parts)+'.json')
    assert read(screen)['trace']==sha(full)
    result=dict(v=v,t=t,mode=mode,scored=False,intervention='placement after reset only',start=first,
        activation=first_affected,overlap_before_activation=span,
        sha=sha(Path(__file__)),test=sha(full),previous=sha(o/'整程.json'),
        state=req['inputs'][f'finish/trajectory.csv.at_{first}'],program=req['program']['program'],
        trigger=trip,reset=reset,observed=datum,shared_fields=measured,streams=test['streams'],turns=records,
        later_alerts=[a for a in new[2:]if int(a['event'])>0],end_mm=test['depth_mm'],seat=test['stop_N'],
        terminal=test['reason'],released=test['release'],held3=test['clear3'],clearance=sha(screen),
        lower_mm=read(screen)['lower_mm'],contact_steps=test['fixture_steps'])
    write(O/v/'重握位置'/mode/(t+'.json'),result)
    print(t,span,test['streams']['2.f64']['common'],datum[0]['operating'],datum[1]['operating'])
    for kind,row in records.items():
        print(kind,round(row['relative_deg'],4),round(row['advance_mm'],6),round(row['torque100_Nm'],4),round(row['max_stop'],3),np.round(row['hand_peak_N'],2))
    print('held3',test['clear3'],'later trips',len(result['later_alerts']),'lower',round(result['lower_mm'],4))
if __name__=='__main__':
    assert __debug__
    if len(sys.argv)==2:eligibility(sys.argv[1])
    else:view(*sys.argv[1:4],*map(int,sys.argv[4:]))
