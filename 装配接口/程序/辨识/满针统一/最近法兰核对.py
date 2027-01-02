"""Refine the closest recorded phase regardless of supply or environment.
This post-run measurement does not enter the controller or the verdict."""
from 进度 import *
from 整程换指核验 import inspect_span
def check(v,t):
    p,g,o=paths(v,t)
    ref=sha(o/'整程.json')
    z=read(o/'整程.json')
    assert z['short_verified'] and z['record']==sha(p/'result.json')
    assert read(p/'manifest.json')['clearance.json']==sha(p/'clearance.json')
    q=read(p/'clearance.json')
    assert q['min_gap_mm']==z['geometry']['min_gap_mm']
    scope=q['fixture'];key=min(scope,key=lambda a:scope[a]['all_steps_lower_mm'])
    clock=scope[key]['t']
    phases=[r for r in lines(p/'finish/trajectory.csv.forces')if int(r['index'])>=0 and int(r['steps'])>0]
    hits=[i for i,r in enumerate(phases) if float(r['t0'])<=clock<=float(r['t1'])]
    info=dict(v=v,t=t,script=sha(Path(__file__)),phase_file=sha(p/'finish/trajectory.csv.forces'),
             global_clearance=sha(p/'clearance.json'),source=ref,anchor_s=clock,part=key,
             official_bound_mm=q['min_gap_mm'],scored=False)
    if hits and 0<hits[0]<len(phases)-1:
        k=hits[0]
        lo=hi=k
        # Include either side of the recorded near point even if the
        # limiting time is very close to an action boundary.
        if k>1 and clock-float(phases[k]['t0'])<.25:lo=k-1
        if k<len(phases)-2 and float(phases[k]['t1'])-clock<.25:hi=k+1
        first,last=[int(phases[b]['index'])for b in (lo,hi)]
        dest=o/f'换抓法兰-{first}-{last}.json'
        inspect_span(v,t,first,last)
        section=read(dest)
        assert section['origin']==ref and not section['score']
        info.update(window=[first,last],local=sha(dest),sampled_mm=min(section['sample_mm']),
              bound_in_sample_box_mm=min(section['interval_enclosure']['min_lower_bound_mm']),
              unresolved=sum(section['interval_enclosure']['unresolved_steps']))
    else:
        info.update(window=None,reason='native minimum outside interior screw actions')
    assert sha(o/'整程.json')==ref
    write(o/'最小法兰间隙定位.json',info)
    print(t,key,info['window'],info['official_bound_mm'],info.get('bound_in_sample_box_mm'))
if __name__=='__main__':assert __debug__;check(*sys.argv[1:3])
