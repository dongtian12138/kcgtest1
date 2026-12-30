"""Audit actual ring excursion in the wrist's forward test and optional extra settling blocks.
The angle is read only after the controller has made its decision.
"""
from pathlib import Path
import json,re,math,argparse,csv
import numpy as np
from 整程 import read,sha

def run(model,r,ev):
    p=ev/'回矩窗口'/(r.name+'.json');vote=read(p)
    m=read(r/'manifest.json');assert sha(r/'manifest.json')==vote['manifest']
    assert sha(model/'model_provenance.json')==vote['model']
    x=read(r/'input.json');s=model/'physics/mate_tables.hpp';c=model/'physics/coupling.hpp'
    for f in (s,c):assert sha(f)==x['source'][str(f.relative_to(model))]
    assert 'phi=d->qpos[m->nq-1]'in c.read_text()
    def param(q):
        with s.open()as stream:
            for row in stream:
                g=re.match('inline constexpr double '+q+r' = ([^;]+);',row)
                if g:return float(g[1])
        raise ValueError(q)
    period=math.degrees(param('base_per_radian'));ramp=param('ramp');te=r.name.startswith('TE_')
    assert abs(period-(8 if te else 120))<1.e-8
    for name in ['poses','sensing','reserve','guard']:
        file='finish/trajectory.csv.'+name;assert sha(r/file)==m[file]
    stem=r/'finish/trajectory.csv'
    wrist=np.memmap(str(stem)+'.sensing','<f8','r').reshape(-1,14)
    pos=np.memmap(str(stem)+'.poses','<f8','r').reshape(-1,31)
    with open(str(stem)+'.reserve')as f:pulses={int(v['index']):v for v in csv.DictReader(f)}
    results=[]
    for a in vote['windows']:
        at=a['probe'];n=a['packets'];h=np.flatnonzero(wrist[:,1]==at)[:n]
        assert len(h)==n==600+24*a['settle_blocks'] and np.all(np.diff(wrist[h,0])==32)
        assert a['brake']['first']==wrist[h[-24],0] and a['brake']['last']==wrist[h[-1],0]
        i=int(wrist[h[0],0]);j=int(wrist[h[-1],0])
        assert i>=2 and j<=len(pos)
        # The observation follows the integrated step. Include its pre-step
        # endpoint as a conservative additional bound on the whole arc.
        phi=np.degrees(pos[i-2:j,30])
        play=pos[i-2:j,29]
        u=wrist[h,5];roll=float(u[0]-u[-24:].mean());record=pulses[at]
        assert abs(roll-float(record['arm_roll_deg']))<1.e-8
        lo,hi=float(phi.min()),float(phi.max())
        # Unwrapped phase interval, including every edge between steps.
        reached=None
        if not te:
            left=math.floor(lo/period);right=math.floor(hi/period)
            reached=right!=left or hi>=period*(left+ramp)
        results.append(dict(turn=a['turn'],probe=at,approved=a['used_for_approval'],
               pulse_request_deg=float(record['pulse_deg']),encoder_tightening_deg=roll,
               samples=n,from_physics_step=i,to_physics_step=j,
               ring_range_deg=[lo,hi],ring_span_deg=hi-lo,ring_net_tightening_deg=float(phi[-1]-phi[1]),
               phase_at_min_deg=lo%period,phase_at_max_deg=hi%period,travel_mm=float(np.ptp(play)),
               J599_steep_sector_intersected=reached))
    d=ev/'制动位姿';d.mkdir(parents=True,exist_ok=True)
    obj=dict(name=r.name,model=vote['model'],input=sha(r/'input.json'),evidence=sha(p),program=sha(Path(__file__)),
       signal=vote['registration']['sensing'],poses=m['finish/trajectory.csv.poses'],table=sha(s),inside=sha(c),
       per_track_deg=period,second_track_offset_deg=period/2 if te else None,
       J599_steep_start_deg=period*ramp if not te else None,records=results,
       note='Ring relative to body. Encoder and ring are different signals. Not a criterion for release or for an electrical connection.')
    (d/p.name).write_text(json.dumps(obj,allow_nan=False,ensure_ascii=False,indent=1)+'\n')
    print(r.name,[(q['turn'],round(q['encoder_tightening_deg'],4),round(q['ring_span_deg'],5),q['J599_steep_sector_intersected'])for q in results])
if __name__=='__main__':
    if not __debug__:raise SystemExit('assertions required')
    k=argparse.ArgumentParser(description=__doc__)
    for s in ['model','trial','ev']:k.add_argument(s,type=Path)
    d=k.parse_args();run(d.model.resolve(),d.trial.resolve(),d.ev.resolve())
