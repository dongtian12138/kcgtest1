"""Check one interval inside a *fresh* primary trajectory against a
recorded ungraded pilot. This tool neither reruns nor modifies a case."""
from 进度 import *
from 接触扇区 import get
from 封存 import reference_rows
from 控制身份 import registered
from 起点与独立整程 import controller_difference,diff
def compare(v,t,prior,relative,upto=None):
    p,g,o=paths(v,t);q,_,stamp=paths(prior,t)
    pilot=D/prior/relative
    config=spec(v);before=spec(prior);r=read(o/'登记.json')
    old=read(stamp/'登记.json')
    for k in ['case','scene','quality','task','assessment','contact','rig','harness','recipe','original','lab']:
        assert r[k]==old[k],k
    assert r['from_tray']and r['controller']==config['assembly']['finish/continuous.cpp']
    assert all(config['assembly'][k]==before['assembly'][k] for k in ('physics/rod.hpp','physics/coupling.hpp',
        'physics/root_bridge.hpp','finish/plant.hpp','finish/socket.bin','finish/evaluate.py','main.py','data/grasp.xml'))
    inp=read(p/'input.json')
    assert not any(inp[k]for k in ('reuse','branch','parent','entry_only','pickup_only','from_grasp'))
    report=O/prior/(relative+'.json');assert report.exists()
    z=read(report);s=read(pilot/'登记.json');d=pilot/'记录'
    assert s['case']==t and not s['scored']and not read(d/'run.json')['warnings']
    assert z.get('entry',z.get('plan'))==s and not z.get('scored',z.get('score'))
    assert read(d/'receipt.json')['registration']==sha(pilot/'登记.json')
    phases=[a for a in lines(d/'trace.csv.forces')if int(a['index'])>=0]
    first,last=int(phases[0]['index']),int(phases[-1]['index'])
    # A following grip can be intentionally superseded. Cap only at a
    # declared *action boundary*, on both the pilot and the fresh course.
    # Preserve the original full comparison and its declared difference.
    upper=last
    if upto is not None:
        last=int(upto)
        assert first<=last<upper and int(phases[0]['act'])==6
        phases=[x for x in phases if int(x['index'])<=last]
        assert int(phases[-1]['index'])==last
        first_ledger=next(x for x in lines(d/'trace.csv.policy')if int(x['index'])==first and x['record']=='turn')
        anchor=int(first_ledger['step'])-int(phases[0]['steps'])
        assert anchor>=0
        pilot_length=sum(int(x['steps'])for x in phases)
    primary=[a for a in lines(p/'finish/trajectory.csv.forces')if int(a['index'])>=0]
    actual=[a for a in primary if first<=int(a['index'])<=last]
    assert len(actual)and int(actual[-1]['index'])>=last
    offset=sum(int(h['steps']) for h in primary if int(h['index'])<first)
    length=sum(int(h['steps']) for h in actual)
    match={}
    for name,label,w,hop in [('2.f64','',22,1),('thread.f64','m2_steps.f64',18,1),
        ('trace.csv.guard','trajectory.csv.guard',78,32),('trace.csv.sensing','trajectory.csv.sensing',14,32),
        ('trace.csv.poses','trajectory.csv.poses',31,1),('trace.csv.mesh','trajectory.csv.mesh',4,1)]:
        file=p/'finish'/label if label else g/name
        new=reference_rows(v,t,file,w,offset//hop,(offset+length)//hop)
        # The meter has its own output buffer. A phase summary can
        # precede the last few samples until the process closes. Never
        # record the temporary length mismatch as a controller difference.
        if hop==1 and len(new)<length and not (g/'summary.json').is_file():
            raise BlockingIOError(f"{name}: {len(new)} of {length} samples visible, check after meter closes")
        saved=get(prior,d/name,w);assert np.isfinite(saved).all()
        if upto is not None:
            n=(anchor+pilot_length)//hop-anchor//hop
            assert n>0 and len(saved)>=n
            saved=saved[:n]
        assert len(saved)==sum(int(a['steps'])for a in phases)if hop==1 else len(saved)>0
        overlap=int(diff(new,saved))
        match[name]=dict(run_rows=len(new),pilot_rows=len(saved),common_rows=overlap,equal=len(saved)==len(new)==overlap,
             pilot=hashlib.sha256(saved).hexdigest(),observed=hashlib.sha256(new).hexdigest())
    doc=dict(graded=False,triggered_motion=False,current=v,t=t,prior=prior,relative=relative,first=first,last=last,
      model_matches=True,actual_header=sha(o/'登记.json'),actual_input=sha(p/'input.json'),controller=registered(v),
      activation=sha(pilot/'登记.json'),pilot=sha(report),changed=controller_difference(config,before['assembly'],s['program']),
      observation_only=True,run_offset=offset,run_steps=length,signals=match,reader=sha(Path(__file__)),
      equal=all(r['equal']for r in match.values()),same_action_summaries=actual==phases)
    if upto is not None:
        doc['pilot_full_end']=upper
        doc['pilot_first_step']=anchor
        doc['limited_to_registered_actions']=True
    write(o/('同段核对-'+str(first)+'-'+str(last)+'.json'),doc)
    print(v,t,first,last,length,doc['equal'],doc['same_action_summaries'],match['2.f64']['common_rows'])
if __name__=='__main__':assert __debug__;compare(*sys.argv[1:])
