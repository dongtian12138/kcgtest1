"""Check the sensor-only and matched-grip summaries without simulation."""
from pathlib import Path
import json,math,statistics,hashlib
here=Path(__file__).resolve().parent;v=here.parents[2]/'验证/换抓';r=v/'随环'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def wrap(x):return (x+22.5)%45.-22.5
def check():
    trials=[]
    for f in sorted((r/'同图').glob('*.json')):
        a=read(f);b=v/'腕机角度'/f.name;old=read(b)
        assert a['program']==sha(here/'复查配准.py')and a['method']==sha(here/'外环配准.py')
        assert not a['scored']and not a['active'] and a['check']==sha(v/'实测时刻对照.json')
        assert a['archive']==sha(b)
        ref=next(x for x in read(v/'实测时刻对照.json')if x['source']==a['archive'])
        assert not ref['alias'] and a['reference']==ref['true_ring_deg']
        assert all(x['input']==y['sha']and x['time_s']==y['time_s'] for x,y in zip(a['frames'],old['input_records'],strict=True))
        assert a['previous']==sum(x['estimate'].get('sector_delta',99)<=.5 for x in old['input_records'])
        assert len(a['frames'])==a['total']
        angles=[x['observation']['angle']for x in a['frames']]
        assert a['usable']==sum(x['observation']['sector_delta']<=.5 for x in a['frames'])
        assert abs(a['estimated']-sum(wrap(t-s) for s,t in zip(angles,angles[1:])))<1.e-10
        assert abs(a['estimated']-a['reference']-a['error'])<1.e-10
        trials.append(a)
    assert len(trials)==11 and sum(x['total']for x in trials)==129 and sum(x['previous']for x in trials)==81
    print('同图新配准',sum(x['usable']for x in trials),'最大净角误差',round(max(abs(q['error'])for q in trials),4))
    for name in ('earlier','current','fixed'):
        p=r/(name+'.json');a=read(p);b=read(p.parent/'校准'/p.name)
        assert a['program']==b['program']==sha(here/'随环落点.py')and not b['scored']and not b['active']
        assert b['identical_inputs_to']==sha(p)and b['observation']==sha(here/'外环配准.py')and b['rerender']==sha(here/'复查配准.py')
        for x,y in zip(a['records'],b['records'],strict=True):
            assert x['turn']==y['turn']
            for u,w in zip(x['views']+[x['opened']],y['views']+[y['opened']],strict=True):
                assert u['inputs']==w['inputs'] and u['clock_s']==w['clock_s']
            for q in y['intervals']:
                assert q['following']==(q['wrist_deg']>1 and q['sleeve_deg']>1 and abs(q['relative_deg'])<=1)
                assert q['eligible']==(q['following']and q['positive']>.55 and q['load']>0 and not q['alarm'])
            ids=[i for i,o in enumerate(y['intervals'])if o['eligible']]
            assert y['selected']==max(ids,key=lambda n:y['intervals'][n]['sleeve_deg'],default=None)
    first=read(r/'未发指令.json')
    assert first['initial']==sha(r/'首次登记.json') and first['program']==sha(here/'初次回握.py')
    assert first['stopped_by_operator'] and not first['scored'] and len(first['streams'])==8
    reg=read(r/'回握登记.json')
    assert reg['unissued']==sha(r/'未发指令.json')and reg['program']==sha(here/'回到承载区.py') and reg['basis']==sha(r/'校准/current.json')
    q=r/'同起点回握.json'
    if not q.exists():return
    x=read(q)
    assert x['registration']==sha(r/'回握登记.json')and x['code']==sha(here/'回握复核.py')
    assert x['archive']==sha(here/'整段复核.py')and x['comparison']==sha(here/'同姿量测.py')
    assert x['shared']>0 and len(x['streams'])==8 and all(o['common']>=x['shared']for o in x['streams'].values()if o['width']not in [14,78])
    a=x['before'];b=x['after'];assert not x['scored']and not x['complete']
    better=b['retained_after_open_mm']>a['retained_after_open_mm'];d=b['from_reset']
    peak=lambda g:max(g['from_reset']['peak_finger_F123_N'])
    assert x['admissible']==(better and peak(b)<=peak(a) and not d['flange_steps'] and not b['events'] and not d['cable_contact_bytes'])
    print('回握前相同步数',x['shared'],'净进给和不增峰同时成立',x['admissible'])
if __name__=='__main__':assert __debug__;check()
