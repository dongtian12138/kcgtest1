"""Compare predictions and the actual registered execution. All intervals
must be disjoint, contiguous and terminate at the physical last sample."""
from 进度 import *
def verify(v,t):
    p,m,o=paths(v,t);active=read(o/'登记.json');formal=read(o/'整程.json')
    assert active['from_tray']and active['program']==spec(v)['root']
    appeal=read(p/'input.json')
    assert not any(appeal[k]for k in ('reuse','branch','parent','entry_only','pickup_only','from_grasp'))
    assert formal['original']=='SEATED_AND_LOADED'and formal['short_verified']and formal['record']==sha(p/'result.json')
    assert t=='C_L15'and v=='P76'
    timeline=[]
    loads=read(o/'接触分解.json')['records']
    rows=lines(p/'finish/trajectory.csv.forces')
    for a,b in ((253,267),(268,282),(283,297),(298,488)):
        path=o/f'同段核对-{a}-{b}.json'
        check=read(path)
        assert check['equal']and check['same_action_summaries']and check['model_matches']
        assert not check['triggered_motion']and not check['graded']
        assert check['actual_header']==sha(o/'登记.json')and check['actual_input']==sha(p/'input.json')
        assert len(check['signals'])==6 and all(x['equal'] and x['observed']==x['pilot']for x in check['signals'].values())
        n=check['run_steps']
        assert check['first']==a and check['last']==b
        assert n==sum(int(z['steps'])for z in rows if a<=int(z['index'])<=b)
        old=O/check['prior']/(check['relative']+'.json')
        prior=read(old)
        assert sha(old)==check['pilot'] and prior.get('scored',prior.get('score')) is False
        if timeline:assert timeline[-1]['end']==check['run_offset']
        doc=next(x for x in loads if x['index']==a)
        assert doc['start']==check['run_offset']
        item={k:doc[k]for k in ['advance_mm','relative_deg','max_stop','hand_peak_N','hand_100ms_N','torque100_Nm','fixture_samples']}
        timeline.append(dict(first=a,last=b,begin=check['run_offset'],count=n,end=check['run_offset']+n,
                      reference=sha(path),prior=check['relative'],driver_changed=bool(check['changed']),drive=item))
    assert timeline[-1]['end']==formal['steps_7680']and not timeline[-1]['driver_changed']
    total=sum(x['count']for x in timeline)
    assert total==formal['steps_7680']-timeline[0]['begin']
    approved=[x for x in lines(p/'finish/trajectory.csv.regrasp')if int(x['release'])]
    assert len(approved)==1 and approved[0]['turn']=='298'
    confirm=next(x for x in lines(p/'finish/trajectory.csv.qualification')if x['turn']=='298')
    assert int(confirm['challenge_n'])==600 and int(confirm['current'])==1
    record=dict(v=v,t=t,observer=sha(Path(__file__)),primary=sha(o/'整程.json'),registered=sha(o/'登记.json'),
                controlled=spec(v)['root'],origin=sha(p/'input.json'),all_closed_samples=total,spans=timeline,scored=False,
                verification=confirm,granted=approved[0],physical_samples=formal['steps'],motion_time_s=formal['sim_s'])
    write(o/'末段独立轨迹复核.json',record)
    print(t,total,formal['steps'],formal['geometry']['min_gap_mm'],formal['alarms'],confirm['actual_work_J'])
if __name__=='__main__':assert __debug__;verify(*sys.argv[1:])
