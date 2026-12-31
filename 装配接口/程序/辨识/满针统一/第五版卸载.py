"""Release and withdrawal from a locally saved loaded turn. This
experiment does not cover a tray pickup and cannot receive a full grade."""
from 进度 import *
from 受力全窗 import worst

def evidence(v,mode):
    old='P52';t='C_L01';i=193
    prior=Path('同抓/swivel/shared_duty/C_L01_193_198')
    home=Path('卸载段/swivel/shared_duty')
    source=home/mode/'C_L01_194_198';base=home/'shared_duty/C_L01_194_198'
    seed=read((O/old/prior).with_suffix('.json'))
    first=read((O/old/base).with_suffix('.json'))
    summary=read((O/old/source).with_suffix('.json'))
    q=D/old/source;d=q/'记录';initial=D/old/prior/'记录'
    setup=read(q/'登记.json');program=setup['program']
    doc=spec(v)
    assert seed['contact']==128 and not seed['scored']and not first['scored']and not summary['scored']
    assert first['exact']and first['source']==summary['source']==sha(initial/'trace.csv.rest_194')
    assert first['control_state']==summary['control_state']==sha(initial/'trace.csv.rest_194.ctrl')
    assert first['total']==28186 and len(first['comparison'])==6 and all(z['equal']for z in first['comparison'].values())
    assert (program['program'],program['regulator'])==(doc['assembly']['finish/continuous.cpp'],doc['assembly']['control/load_guard.hpp'])
    assert summary['config']==sha(q/'登记.json')
    for k,col in summary['comparison'].items():assert sha(d/k)==col['sha']
    assert read(d/'run.json')['warnings']==[]
    h=raw(d/'thread.f64',18);a=raw(d/'2.f64',22)
    before=raw(initial/'thread.f64',18)
    rows=lines(d/'trace.csv.forces')
    assert rows[0]['index']=='194'and rows[-1]['index']=='-1'and int(rows[-1]['steps'])==23040
    assert sum(int(z['steps'])for z in rows if int(z['index'])>=0)==len(a)==len(h)==summary['total']
    assert not lines(d/'trace.csv.events')and summary['clear3']and not summary['alerts']
    initial_load=np.flatnonzero(before[:,10]>0)
    first_tick=int(initial_load[0])
    end=int(lines(initial/'trace.csv.forces')[0]['steps'])
    assert first_tick<end and (before[first_tick:end,10]>0.).all()
    release=lines(d/'trace.csv.regrasp')[-1]
    assert int(release['turn'])==i and all(int(release[k])==1 for k in ['valid','balanced','work','views','release'])
    f=lines(d/'trace.csv.qualification')[-1]
    assert int(f['challenge_n'])==600 and int(f['eligible'])and int(f['above_work'])
    assert float(f['actual_work_J'])>float(f['required_J'])
    assert max(float(f[x])for x in ('approach_peak_Nm','pulse_peak_Nm'))>float(f['required_Nm'])
    ordered=lines(d/'trace.csv.transfer_state')[-1]
    assert int(ordered['evidence'])and int(ordered['new_ready'])
    departure=lines(d/'trace.csv.departure')[-1]
    assert departure['observed']=='CLEAR'and int(departure['packets'])==720
    readings=[json.loads(x)for x in (d/'camera/optics.jsonl').read_text().splitlines()]
    assert len(readings)==1 and readings[0]['compatible']and len(readings[0]['evidence']['readings'])==2
    assert (h[:,9:11]>0.).all()and (h[:,13]==128).all()and (h[:,14]>0).all()
    idx=sum(int(z['steps'])for z in rows if 0<=int(z['index'])<int(release['open']))
    assert idx>0 and len(h)-idx>23040
    assert not a[idx:,[4,10,16,9,15,21]].any()
    assert not (d/'cable_hand.f64').stat().st_size
    assert not a[:,[9,15,21]].any()
    contact=a[:,[19,13,7]]
    def report(y):
        return dict(total=len(y),seat_min_N=y[:,10].min(),thread_min_N=y[:,9].min(),pair_min=int(y[:,13].min()),
             contact_floor_N=y[:,14].min(),end_mm=y[-1,16],span_mm=float(np.ptp(y[:,16])))
    data=dict(scored=False,from_tray=False,model=doc['model'],version=v,origin=source.as_posix(),
         calibration_case=t,control=program,reference_origin=prior.as_posix(),previous=sha((O/old/prior).with_suffix('.json')),
         first_seat_in_original=first_tick,original_drive_ticks=end,original_guard=seed['alerts'],original_release=False,
         verified_boundary=first['comparison'],boundary_config=sha((O/old/base).with_suffix('.json')),restored=sha((O/old/source).with_suffix('.json')),
         from_hold=report(h),from_open=report(h[idx:]),last3=report(h[-23040:]),camera=readings[0],release=release,proof=f,
         transfer=ordered,departure=departure,alarms=summary['alerts'],hand_peak_from_hold=contact.max(0).tolist(),
         hand_100ms_from_hold=[worst(x,100)[0]for x in contact.T],script=sha(Path(__file__)))
    write(O/v/'末段卸载复核.json',data)
    print('short',v,mode,first_tick,len(h),data['last3'],np.round(contact.max(0),3))
if __name__=='__main__':assert __debug__;evidence(*sys.argv[1:3])
