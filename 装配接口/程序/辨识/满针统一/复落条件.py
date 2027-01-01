"""Necessary, deliberately overinclusive guards for two proposed re-grasps.
An earlier failed run without a released grip says nothing about an unseen
later grip. No score is inferred from any overlap or from this analysis."""
from 进度 import *

def inspect_signals(a,b,tick):
    last=None;stalled=0;arms=[];tactile=[];allids=[]
    for y in a:
        if float(y['reject'])!=0. or float(y['success'])!=1.:
            raise ValueError('rejected registration not supported by screen')
        index=int(y['index'])
        assert last is None or index>last['index']
        take=float(y['delta']);high=float(y['operating'])>26.6
        if last is not None:stalled=stalled+1 if take<.35 else 0
        revisit=high and take<=tick
        if revisit and last is not None and last['unresolved']:
            tactile.append(index)
        # Associate each accepted view with the latest preceding datum,
        # never assume uniform action numbering or a fixed turn duration.
        images=[z for z in b if z['valid'] and z['slot']>index]
        current=dict(index=index,advance_mm=float(y['advance']),feed_mm=take,unresolved=revisit,
                     stalled=stalled,high=high,images=[s['slot'] for s in images])
        if last:
            last['images']=[n for n in last['images'] if n<index]
        allids.append(current);last=current
    for r in allids:
        if r['unresolved'] and r['stalled']>=2 and r['images']:arms.extend(r['images'])
    return dict(optical_maximal_slots=arms,tactile_maximal_datums=tactile,datums=[x for x in allids if x['high']])

def check(v,t):
    p,g,o=paths(v,t)
    base=read(o/'登记.json');assert base['from_tray']
    r=read(o/'整程.json')
    assert sha(p/'result.json')==r['record']and r['trial']==t
    datum=p/'finish/trajectory.csv.datum';cam=g/'camera/band.jsonl'
    assert sha(datum)==read(p/'manifest.json')['finish/trajectory.csv.datum']
    if not cam.is_file():
        # No verified optical stream means no conclusion about that method.
        assert 'finish/外环角观测.py' not in spec(v)['assembly'] or not read(o/'落指视角.json')['beam']
        views=[]
    else:
        views=[json.loads(l)for l in cam.read_text().splitlines()];z=read(o/'落指视角.json')
        assert [(x['slot'],x['valid'])for x in views]==[(x['slot'],x['accepted']) for x in z['beam']]
    tick=read(p/'start/start.json')['case']['quant']
    summary=inspect_signals(lines(datum),views,tick)
    return dict(v=v,t=t,source=sha(o/'整程.json'),observed=sha(datum),camera=sha(cam)if cam.exists()else None,
         tick_mm=tick,prior_pass3=r['short_verified'],**summary)
def main(args):
    items=[check(*k.split('/'))for k in args]
    for x in items:print(x['v'],x['t'],x['optical_maximal_slots'],x['tactile_maximal_datums'])
    write(O/'P75/重握条件上界.json',dict(source=sha(Path(__file__)),observational_only=True,scored=False,
        necessary_conditions_only=True,rows=items))
if __name__=='__main__':assert __debug__;main(sys.argv[1:])
