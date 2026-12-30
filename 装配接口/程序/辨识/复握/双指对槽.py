"""Can a transverse shift join the two favorable pad contacts at 60°?
No online optimization, no geometry changes, no inspection threshold change.
Use the same code and phase reference as the earlier exact-wrist scan.
"""
from pathlib import Path
import inspect,sys,numpy as np,hashlib,json,csv,math
import 腕角配准 as prior
here=Path(__file__).resolve().parent
def run(z,dest):
    # F2 is the fixed finger. Its radial direction is approximately at
    # -30 degrees in the frozen_hand body frame. The two other contact
    # azimuths change in opposite directions for a translation along that ray.
    table=dest/'实握载荷/转腕/TE_L09.csv'
    with table.open()as f:g=[u for u in csv.DictReader(f)if float(u['palm_deg'])==60.]
    centres=[float(max(g,key=lambda t:float(t[name]))['reset_deg']) for name in ('best_F1','best_F3')]
    mean=sum(centres)/2.;distance=math.radians(abs(centres[1]-centres[0])/2.)*23.6728/math.sin(math.pi/3)
    print('two edges',centres,'aim',mean,distance,flush=True)
    basis=inspect.getsource(prior.screen).split('    assert span-reserve')[0]
    code=basis+'''    assert 0<mean<10.5 and .3<distance<1.5
    for width in (-distance,0.,.5*distance,distance,1.5*distance,2*distance):
        for shift1 in np.arange(-2.,2.01,.25):
            test(60.,mean+shift1,bias=width)
        print('at',round(width,3),flush=True)
    return out
'''
    a=dict(vars(prior),mean=mean,distance=distance);exec(compile(code,'<paired flanks>','exec'),a)
    rows=a['screen'](z,dest)
    items=[i for i in rows if i.get('ball') is not None]
    best=max(items,key=lambda t:t['ball'])
    positive=max(items,key=lambda t:min(t['best_F1'],t['best_F3']))
    def concise(x):
        return {k:x[k]for k in ['offset','reset_deg','best_F1','best_F2','best_F3','ball','ball_direct','side','side_sideN']}
    compare=[]
    for width in sorted(set(x['offset']for x in rows)):
        group=sorted((r for r in rows if r['offset']==width),key=lambda t:t['reset_deg'])
        brief=dict(shift=width,mid=group[8]['reset_deg'],nominal=group[8].get('ball'),min_in_one_degree=min(x.get('ball',0.)for x in group[4:13]),
             max_in_one_degree=max(x.get('ball',0.)for x in group[4:13]),persistence=min(x.get('ball',0.)for x in group))
        compare.append(brief)
    data=dict(reference=prior.sha(table),code=prior.sha(Path(__file__)),routine=prior.sha(Path(prior.__file__)),fingers=centres,offset_analytic=distance,
              middle=mean,scored=False,closed_loop=False,configurations=len(rows),solutions=len(items),max_balanced=concise(best),best_weak=concise(positive),
              comparisons=compare)
    p=dest/'实握载荷/双指对槽';p.mkdir(exist_ok=True,parents=True);path=p/'TE_L09.csv'
    with path.open('w')as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),lineterminator='\n');w.writeheader();w.writerows(rows)
    data['grid']=prior.sha(path);path.with_suffix('.json').write_text(json.dumps(data,indent=1,allow_nan=False)+'\n')
    print(concise(best));print(concise(positive))
if __name__=='__main__':
    assert __debug__;run(Path(sys.argv[1]),Path(sys.argv[2]))
