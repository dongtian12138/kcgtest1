"""Replay L's recorded final release predicate. Keep the decision separate from
the post-motion shoulder reaction. No physical state enters the predicate."""
import csv,sys,os,json,hashlib,argparse,math
from pathlib import Path
import numpy as np
from 整程 import read,sha
def assess(x):
    m=read(x/'manifest.json');y=read(x/'result.json');entry=read(x/'input.json')
    assert y.get('hold',{}).get('steps')==23040
    fields={}
    def get(label):
        k='finish/trajectory.csv.'+label
        assert m[k]==sha(x/k),k
        fields[label]=m[k]
        with (x/k).open()as h:return list(csv.DictReader(h))
    vote=get('qualification');pre=get('preload')
    assert len(vote)==len(pre)
    slope=.00762/(2*math.pi*.020);bound=20.*(.45-slope)/(1.+.45*slope)
    ok=[]
    for q,z in zip(vote,pre):
        assert q['turn']==z['turn']
        yes=lambda k:q[k]=='1'
        h=float(z['lever_mm']);spread=float(z['spread_mm'])
        if z['observable']=='1':assert bool(h-spread>bound)==(z['positive']=='1')
        high=z['positive']=='1';motion=(yes('prior')or h>bound)and yes('above_work')
        permit=(yes('condition') and yes('eligible')and not yes('ambiguous') and
            (not yes('pressure_test')or yes('observed_decrease')) and (high or motion))
        assert permit==yes('current')==(z['accepted']=='1')
        if permit:
            ok.append(dict(turn=int(q['turn']),step=int(q['step']),valid=bool(yes('condition')),reserve=bool(yes('eligible')),
                 positive=high,support_probe=bool(yes('pressure_test')),separate_motion_work=bool(motion),
                 reduced_noise_margin=bool(yes('observed_decrease')),ambiguous=bool(yes('ambiguous')),
                 lever_mm=h,uncertainty_mm=spread,excess_mm=h-spread-bound,loaded_N=float(z['loaded_N']),
                 loaded_Nm=float(z['loaded_Nm']),relieved_N=float(z['relieved_N']),relieved_Nm=float(z['relieved_Nm']),
                 capacity_Nm=float(q['balanced_capacity'])))
    return dict(result=sha(x/'result.json'),manifest=sha(x/'manifest.json'),input=sha(x/'input.json'),outcome=y['outcome'],
         source=entry['source']['finish/continuous.cpp'],rule=entry['source']['finish/transmission.hpp'],
         entries=len(vote),approved=ok,reference_mm=bound,observations=fields,withdrawn=y['checks']['opened_and_withdrawn'],
         turns=y['n_turns'],rotation_deg=y['net_nut_deg'],handoff=y['handoff_reason'],handoff_mm=y['handoff_mm'],
         stop_seen=y['checks']['seat_reaction_seen'],hold_stop_N=y['hold']['stop_normal_sum_N'],
         hold_thread_N=y['hold']['thread_normal_sum_N'],contacts=y['hold']['pin_sites_in_loaded_groups_min'],
         final_mm=y['final_depth_mm'])
def run(L,r,ev):
    tag=r.name;meter=r.with_name(tag+'-meter');setup=read(meter/'registration.json')
    ref=L/'辨识/运行'/setup['lab']/setup['quality']/setup['case']
    old=assess(ref);new=assess(r)
    assert old['source']==new['source']==sha(L/'辨识/控制器/finish/continuous.cpp')
    assert old['rule']==new['rule']==sha(L/'辨识/控制器/finish/transmission.hpp')
    assert old['input']==read(meter/'paired.json')['original_input']
    assert new['input']==read(meter/'paired.json')['current_input']
    f=r/'finish/m2_steps.f64';assert sha(f)==read(r/'manifest.json')['finish/m2_steps.f64']
    a=np.memmap(f,'<f8','r').reshape(-1,18)
    assert np.max(a[-23040:,10])<=new['hold_stop_N'][1]+1.e-7
    for item in new['approved']:
        i=item['step']-1;assert 0<=i<len(a)
        item['post_hoc']=dict(step_index=i,shoulder_at_vote_N=a[i,10],max_shoulder_through_vote_N=a[:i+1,10].max(),
            shoulder_to_end_N=a[i:,10].max(),body_at_vote_mm=a[i,16],thread_at_vote_N=a[i,9],pairs_at_vote=int(a[i,13]),seal_at_vote_N=a[i,14])
    q=dict(name=tag,model=setup['model'],script=sha(Path(__file__)),reference=old,actual=new,
           simulation_approved_without_seating=bool(new['approved'] and new['withdrawn']and not new['stop_seen']),
           scope='Only the final boolean is replayed from recorded evidence. The previous M2 trial is a historical comparison.')
    ev.mkdir(exist_ok=True,parents=True)
    (ev/(tag+'.json')).write_text(json.dumps(q,indent=1,allow_nan=False,ensure_ascii=False)+'\n')
    print(tag,new['outcome'],len(new['approved']),new['withdrawn'],new['hold_stop_N'],flush=True)
if __name__=='__main__':
    if not __debug__:raise SystemExit('enable checks')
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('project','trial','evidence'):p.add_argument(k,type=Path)
    d=p.parse_args();run(d.project.resolve(),d.trial.resolve(),d.evidence.resolve())
