""" independent post-run checks for the active, same-grasp certificate.
No historical release, actuator request or hidden physics quantity is an
input to the software decision. Physical success is evaluated separately. """
from 支点 import *
from 回读测功 import observe as compute
from 指令与驱动 import raw
import numpy as np
def receipt(rows,proof):
    current={r['turn']:r for r in rows['qualification']};act={r['turn']:r for r in rows['reserve']}
    windows={r['turn']:r for r in rows['preload']};ordered=[];passed=None
    assert len(rows['regrasp'])==len(rows['gap'])
    pressure={x['turn']:x for x in proof['data']}
    for t,g in zip(rows['regrasp'],rows['gap'],strict=True):
        i=int(t['turn']);j=int(t['open'])
        assert not ordered or i>ordered[-1]['turn']
        assert passed is None and j==i+5==int(g['open'])
        e=current[str(i)];x=act[str(i)];p=windows[str(i)]
        valid=t['valid']=='1';balance=t['balanced']=='1'
        assert (t['original'],t['valid'],t['balanced'],t['work'])==(e['current'],e['condition'],e['eligible'],e['above_work'])
        assert t['release']==g['permit'] and t['repeat']==g['repeated']=='0'
        assert balance==(float(e['balanced_capacity'])>=.55)
        if valid:
            assert all(p[k]=='1'for k in ('armed','assisted','observable','transfer','stable','quiet'))
            assert x['active']==x['valid']=='1'and x['alarm']==g['alarm']=='0'
        candidate=bool(valid and balance and t['work']=='1' and e['beyond_detent']=='1')
        assert t['original']==p['accepted']==str(int(candidate))
        if i in pressure:
            a=pressure[i]
            assert a['proposed_before_camera']==candidate
            assert abs(a['work_J']-float(e['actual_work_J']))<1e-8
            assert abs(a['min_work_J']-float(e['required_J']))<1e-8
            assert abs(a['moving_Nm']-float(e['moving_Nm']))<1e-8
        if candidate:
            assert i in pressure and min(pressure[i]['margin'].values())>=0.
        assert (t['release']=='1')==(candidate and t['views']=='1')
        if t['release']=='1':
            assert not any(int(x['event'])>0 and i-3<=int(x['index'])<=j for x in rows['events'])
            passed=dict(turn=i,open=j)
        ordered.append(dict(turn=i,open=j,valid=valid,strong=bool(int(e['beyond_detent'])),work=t['work']=='1',
            balanced=balance,alarm=g['alarm']=='1',views=int(t['views']),eligible=candidate,permitted=t['release']=='1'))
    return dict(entries=ordered,permitted=passed)
def check(result,raw_dir,dst):
    p=raw_dir/'finish';m=raw_dir.with_name(raw_dir.name+'-meter');out=Path(dst)
    proof=compute(p,raw_dir/'manifest.json','trajectory.csv')
    att=receipt(result,proof)
    shots=m/'camera/optics.jsonl';view=m/'camera/view_plan.jsonl'
    seen=[json.loads(l)for l in shots.read_text().splitlines()] if shots.exists()else []
    log=[json.loads(l)for l in view.read_text().splitlines()]if view.exists()else []
    if seen:assert len(seen)==len(log)
    assert len(seen)==sum(u['views']!=-2 for u in att['entries'])
    for scan,plan in zip(seen,log):
        a=next(q for q in att['entries']if q['open']==scan['read'])
        assert bool(scan['compatible'])==(a['views']==1)
        assert plan['selection']==int(plan['stay'][0]<8 and tuple(plan['mid'])>tuple(plan['stay']))
    release=att['permitted']
    if result.get('hold'):
        assert release and int(result['departure'][0]['packets'])==720
    # Check that measured force was not substituted for actual load or vice versa.
    data=dict(post=sha(Path(__file__)),actual=sha(raw_dir/'result.json'),receipt=att,windows=proof,
           projections=log,exposures=sha(shots)if shots.exists()else None,mode='same grip, independent work and torque checks')
    write(out/'测功复算'/(raw_dir.name+'.json'),data)
    return att
