"""Report measured wrist, physical screw advance, real digit contacts, trips
and the subsequent low-load registration independently. Diagnostic only."""
import sys,json,csv,argparse,math
from pathlib import Path
import numpy as np
from 同起点 import read,table,digest,sha
def summary(q,tag,dst):
    root=q.parent;job=read(root/'plan.json');turn=job['at']+15;mode=q.name
    policy=read(q/'policy.json') if (q/'policy.json').exists()else None
    spec=read(dst/'同起点/参照'/(tag+'.json'))
    assert job['manifest'] and job['station']==spec['station'] and job['model']==spec['model']
    assert job['lib']==sha(root/'probe.so') and job['patched']==sha(root/'probe.cpp')
    status=read(q/'run.json')
    assert status['warnings']==[]
    def rows(name):return table(q/('trace.csv.'+name))
    records={int(x['index']):x for x in rows('forces')if int(x['index'])>=0}
    num=sum(int(e['steps'])for e in records.values())
    def matrix(name,n):
        p=q/name
        assert p.stat().st_size==num*n*8,(name,num,p.stat().st_size)
        return np.memmap(p,'<f8','r',shape=(num,n))
    force=matrix('2.f64',22);physical=matrix('thread.f64',18)
    assert not np.any(~np.isfinite(physical))
    plan=rows('plan');votes=rows('qualification');alarms=rows('events')
    for x in plan:assert abs(float(x['phase_deg']))<=7.5
    shared={}
    first=min(records)
    if first==job['at']:
        for k,v in spec['streams'].items():
            shared[k]=digest(q/k,0,v['rows'],v['cols']);assert shared[k]==v['hash']
        assert votes[0]==spec['expected']
    else:
        assert policy is not None and policy['first']==first
    steps={k:sum(int(r['steps'])for j,r in records.items()if j<k) for k in records}
    obs=[r for r in rows('datum')if int(r['success'])]
    for r in obs:assert int(r['n'])==60
    rec=dict(case=tag,mode=mode,first=first,code=sha(Path(__file__)),provenance=job,policy=policy,
             frames=num,scored=False,shared=shared,returned=dict(code=status['code'],decision=status['decision']),
             plan=plan,votes=votes,alarms=alarms,rim=obs,turn=None,
             sha={f.name:sha(f)for f in q.iterdir()if f.is_file()and f.name in ['2.f64','thread.f64','bearing.f64','run.json','trace.csv.poses','trace.csv.guard','trace.csv.sensing','trace.csv.mesh','trace.csv.forces','trace.csv.datum','trace.csv.events','trace.csv.reserve','trace.csv.policy','trace.csv.qualification','trace.csv.engagement','trace.csv.plan']})
    if turn in records:
        a=records[turn];j=steps[turn];n=int(a['steps']);finish=j+n
        force3=force[j:finish,[19,13,7]]
        tau=force[j:finish,[20,14,8]]*.001
        def avg(x,size):
            a=np.cumsum(np.vstack([np.zeros((1,x.shape[1])),x]),axis=0)
            return (a[size:]-a[:-size])/size
        motion,=[w for w in rows('policy')if int(w['index'])==turn and w['record']=='turn']
        observed=next((w for w in votes if int(w['turn'])==turn),None)
        if not status['code']:
            assert observed is not None and (turn+5)in records
            if (turn+12)in records:
                assert [int(records[turn+k]['act'])for k in range(6,13)]==[2,0,3,0,2,3,12]
                assert len(obs)==2 and [int(v['index'])for v in obs]==[turn-3,turn+12]
        sweep=math.degrees(float(a['spin1'])-float(a['spin0']))
        dz=float(a['depth1'])-float(a['depth0'])
        stamp=next((x for x in plan if int(x['action'])==turn),None)
        assert stamp is not None and float(stamp['sweep_deg'])==17.5
        assert abs(physical[j,16]-float(a['depth0']))<1.e-6
        assert abs(physical[finish-1,16]-float(a['depth1']))<1.e-6
        assert abs(float(a['max_stop'])-max(physical[j:finish,10]))<1.e-5
        window=min(n,768)
        groups=avg(tau,window);i=int(np.argmax(groups.sum(axis=1)))
        held=records.get(turn+5)
        d1=next((e for e in obs if int(e['index'])==turn-3),None)
        d2=next((e for e in obs if int(e['index'])==turn+12),None)
        g=next((w for w in alarms if int(w['index'])==turn and int(w['event'])>0),None)
        fmax=force3.max(axis=0)
        rec['turn']=dict(index=turn,steps=n,window=window,command_deg=float(motion['command_deg']),wrist_deg=float(motion['wrist_deg']),
            wrist_dz_mm=float(motion['axial_mm']),spin_deg=sweep,feed_mm=dz,lead_mm=sweep*7.62/360,
            spin_after_open_deg=math.degrees(float(held['spin1'])-float(a['spin0'])) if held else None,
            feed_after_open_mm=float(held['depth1'])-float(a['depth0']) if held else None,depth_after_open_mm=float(held['depth1'])if held else None,
            wrist_force_avg_N=float(motion['Favg_N']),wrist_moment_avg_Nm=float(motion['Mavg_Nm']),
            trigger=int(g['event'])if g else 0,authorized=bool(int(observed['current']))if observed else None,
            stop_max_N=float(physical[j:,10].max()),forces_F123_peak_N=fmax.tolist(),
            forces_F123_100ms_N=avg(force3,window).max(axis=0).tolist()if window==768 else None,
            forces_F123_10ms_N=avg(force3,77).max(axis=0).tolist()if n>=77 else None,
            peak_torque_Nm=float(tau.sum(1).max()),peak_100ms_Nm=float(groups[i].sum())if window==768 else None,
            torque_at_100ms_F123_Nm=groups[i].tolist()if window==768 else None,
            simultaneous_step=j+i,
            repeat_height_mm=float(d1['observed'])-float(d2['observed']) if d1 and d2 else None)
        print(tag,mode,turn,round(sweep,5),round(dz,6),np.round(fmax,2),rec['turn']['authorized'],rec['turn']['trigger'])
    else:
        assert status['code']
        print('stopped before turn',tag,mode,status['decision'])
    out=dst/'动作';out.mkdir(parents=True,exist_ok=True)
    (out/(tag+'_'+mode+'.json')).write_text(json.dumps(rec,indent=1,allow_nan=False,ensure_ascii=False)+'\n')
if __name__=='__main__':
    if not __debug__:raise SystemExit('requires assertions')
    for d in sys.argv[2:]:
        p=Path(d).resolve()
        summary(p,p.parent.name,Path(sys.argv[1]))
