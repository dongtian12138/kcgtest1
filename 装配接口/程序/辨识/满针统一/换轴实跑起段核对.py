"""Read a completed initial segment of a new tray run against its earlier
bounded, ungraded handoff experiment. This does not decide any outcome."""
from 进度 import *
from 封存 import reference_rows

def take(v,t,prior,source,end):
    p,g,o=paths(v,t)
    m=spec(v)
    stamp=read(o/'登记.json');input=read(p/'input.json')
    assert stamp['from_tray']and stamp['program']==m['root']
    assert not any(input[a] for a in ('reuse','entry_only','pickup_only','from_grasp','branch','parent'))
    d=Path('轴系短段/axes')/(t+'_0_'+str(end))
    pilot=(O/prior/d).with_suffix('.json')
    b=read(pilot);header=read(D/prior/d/'登记.json')
    assert not b['scored']and not b['from_tray']and b['launch']==sha(D/prior/d/'登记.json')
    assert b['policy']['control']==m['assembly']['finish/cable_view.py']
    assert header['model']==source and header['trial']==t and header['prototype']['program']==m['assembly']['finish/continuous.cpp']
    assert spec(prior)['assembly']['control/load_guard.hpp']==m['assembly']['control/load_guard.hpp']
    controls=read(p/'finish/request.json')
    cases={k:dict(earlier=header['inputs'][k],fresh=sha(p/k))for k in ('pickup/prefix.json','start/packets.npz','start/carry.npz','finish/cable_image.npz')}
    assert controls['initial']==cases['start/carry.npz']['fresh']
    phases=[a for a in lines(p/'finish/trajectory.csv.forces') if 0<=int(a['index'])<=end]
    assert phases and int(phases[-1]['index'])==end
    prefix=sum(int(a['steps'])for a in phases)
    match={}
    for k,file,width,hop in [('2.f64',g/'2.f64',22,1),('thread.f64',p/'finish/m2_steps.f64',18,1),
                  ('trace.csv.poses',p/'finish/trajectory.csv.poses',31,1),('trace.csv.mesh',p/'finish/trajectory.csv.mesh',4,1),
                  ('trace.csv.sensing',p/'finish/trajectory.csv.sensing',14,32),('trace.csv.guard',p/'finish/trajectory.csv.guard',78,32)]:
        ref=b['initial_same_steps'][k];n=prefix//hop
        a=reference_rows(v,t,file,width,0,n);assert len(a)==n
        h=hashlib.sha256(memoryview(a)).hexdigest()
        match[k]=dict(earlier_rows=ref['rows'],fresh_rows=n,earlier=ref['sha'],fresh=h,identical=(ref['rows']==n and ref['sha']==h))
    corrected=controls['corridor']['parameters']==b['policy']['steering']
    # prefix.json also contains the elapsed *host* time spent on
    # pickup. Preserve both byte digests; compare every other field.
    key='pickup/prefix.json';ref=paths(source,t)[0]
    assert sha(ref/key)==cases[key]['earlier']
    x,y=read(ref/key),read(p/key)
    clock=dict(earlier=x['seconds'],fresh=y['seconds'])
    changed=sorted(k for k in set(x)|set(y) if k not in x or k not in y or x[k]!=y[k])
    exact=all(a['fresh']==a['earlier']for a in cases.values())
    equality=set(changed)<={'seconds'} and all(a['fresh']==a['earlier']for k,a in cases.items()if k!=key)
    signals=all(a['identical']for a in match.values())
    item=dict(v=v,t=t,start=0,last=end,steps=prefix,from_tray=True,pilot=sha(pilot),version=sha(O/v/'定版.json'),
          controller=m['root'],actual=sha(o/'登记.json'),input=sha(p/'input.json'),same_observations=equality,exact_all_files=exact,host_times=clock,changed_prefix_fields=changed,
          same_steering=corrected,same_six_streams=signals,inputs=cases,signals=match,reader=sha(Path(__file__)),scored=False)
    write(o/'换轴前段对照.json',item)
    print(t,prefix,'input',equality,'steering',corrected,'all six',signals,[k for k,row in match.items()if not row['identical']])
if __name__=='__main__':
    assert __debug__;take(*sys.argv[1:5],int(sys.argv[5]))
