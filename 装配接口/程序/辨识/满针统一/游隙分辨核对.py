"""Test only a decision to retain the existing lead-in controller.
The floated travel is a tactile estimate. It is not the plug position.
The accepted portion of an abort is never treated as a finished drive."""
from 进度 import *
from 起扣复现 import pilot
from 试段 import control
from 起点与独立整程 import controller_difference
import re

def screen(v):
    m=cmodel(v);doc=spec(v);root=O/v
    cfg=m/'physics/mate_tables.hpp'
    assert sha(cfg)==doc['assembly']['physics/mate_tables.hpp']
    width=2*float(re.search(r'constexpr double half = ([0-9.]+);',cfg.read_text()).group(1))
    assert width==2*half(v)
    channel=m/'physics/sample.hpp'
    assert 'quant(motion[i], i < 3 ? a.quant' in channel.read_text()
    assert sha(channel)==doc['assembly']['physics/sample.hpp']
    primary=read(root/'统一实跑表.json')['main'];records=[]
    for reg in sorted((root/'记录').glob('*/登记.json')):
        t=reg.parent.name;p,g,o=paths(v,t)
        if not ((o/'整程.json').exists()or(o/'求解中止.json').exists()):continue
        assert doc['root']==read(reg)['program']
        path=p/'finish/trajectory.csv.datum';record=read(p/'start/start.json')['case'];step=record['quant']
        assert step>0 and step<width
        rows=[]
        for q in lines(path):
            if not int(q['success'])or int(q['reject']):continue
            a=float(q['advance'])
            # Potential change only. The actual controller also requires
            # a forward turn, no bearing, and no known prior support.
            r=dict(measure=int(q['index']),travel_mm=a,samples=int(q['n']),bin_mm=step,
                   original=a<width,proposed=a-step<=width,unresolved=a>=width and a-step<=width)
            rows.append(r)
        records.append(dict(t=t,primary=t in primary,profile=sha(p/'start/start.json'),ledger=sha(path),probe=rows))
    assert sum(r['primary']for r in records)==len(primary)
    changes=[(r['t'],q['measure'],q['travel_mm'])for r in records for q in r['probe']if q['unresolved']]
    write(root/'游隙读数筛查.json',dict(v=v,policy=doc['root'],sensor=sha(channel),travel_reference=sha(cfg),
                 range_mm=width,observations=records,possible_changes=changes,scored=False,reader=sha(Path(__file__))))
    print(len(records),'potential changes',changes)

def measure(v,t,j,k,mode):
    p,g,o=paths(v,t);parent=read(o/'求解中止.json')
    assert parent['first_unfinished']==j and parent['native_score']is None
    b=read(o/'局部域复核.json');assert b['reference']==sha(o/'求解中止.json') and b['after_stop_steps']==0
    loc=Path('试段')/mode/f'{t}_{j}_{k}';f=(O/v/loc).with_suffix('.json');z=read(f)
    d=D/v/loc/'记录';r=read(d.parent/'登记.json');before=parent['full_before_step']
    assert z['plan']==r and z['inputs']==sha(d.parent/'登记.json')==read(d/'receipt.json')['registration']
    assert not z['score']and not r['from_tray']and r['pre_steps']==before
    assert parent['station']==r['inputs'][f'finish/trajectory.csv.at_{j}']
    assert r['program']['program']==hashlib.sha256(control(v,mode).encode()).hexdigest()
    assert set(controller_difference(spec(v),spec(v)['assembly'],r['program']))=={'finish/continuous.cpp'}
    assert int(lines(d/'trace.csv.forces')[0]['index'])==j
    branches=[]
    for new in (False,True):
        if new:
            a=pilot(v,d/'2.f64',22)
            h=pilot(v,d/'thread.f64',18)
            q=pilot(v,d/'trace.csv.guard',78)
            for name,x in [('2.f64',a),('thread.f64',h),('trace.csv.guard',q)]:
                assert z['streams'][name]['sha']==hashlib.sha256(x).hexdigest()
            n=int(lines(d/'trace.csv.forces')[0]['steps'])
        else:
            a=raw(g/'2.f64',22)[before:];h=raw(p/'finish/m2_steps.f64',18)[before:]
            q=raw(p/'finish/trajectory.csv.guard',78)[before//32:];n=len(a)
            assert n==parent['matched']['2.f64']['rows']
            old=a
        assert len(a)==len(h) and n>0
        if new:
            n0=min(n,len(old));same=np.flatnonzero((a[:n0].view('u8')!=old[:n0].view('u8')).any(1))
            count=int(same[0])if len(same)else n0
            assert count==z['streams']['2.f64']['common']>0 and n>len(old)
        # The end of this action and the common duration are both shown.
        def inspect(limit):
            force=a[:limit,[19,13,7]];peak=float(force.max())
            idx,digit=map(int,np.unravel_index(force.argmax(),force.shape))
            prior=q[q[:,0]<before+idx+1]
            return dict(steps=limit,body_mm=float(h[limit-1,16]),peak_N=force.max(0).tolist(),
                   overall_N=peak,at_step=idx+1,digit=digit+1,
                   preceding_risk_N=None if not len(prior) else float(prior[-1,60-digit]),
                   tooth_max_N=float(h[:limit,9].max()),most_negative_gap_mm=float(h[:limit,17].min()))
        branches.append(dict(complete_action=new,common=inspect(len(old)),observed=inspect(n)))
    result=dict(v=v,t=t,mode=mode,start=j,slot_end=k,station=parent['station'],scored=False,
      primary_aborted=sha(o/'求解中止.json'),geometry=sha(o/'局部域复核.json'),pilot=sha(f),unchanged_steps=count,
      controls=dict(baseline=spec(v)['assembly']['finish/continuous.cpp'],alternative=r['program']['program']),
      branches=branches,max_including_next=z['peak'],fixture_steps=z['fixture_steps'],events=z['alerts'],reader=sha(Path(__file__)))
    write(O/v/'入口同状态'/(t+'_'+mode+'.json'),result)
    print('identical',count)
    for d in branches:print(d)
if __name__=='__main__':
    assert __debug__
    if len(sys.argv)==2:screen(sys.argv[1])
    else:measure(*sys.argv[1:3],int(sys.argv[3]),int(sys.argv[4]),sys.argv[5])
