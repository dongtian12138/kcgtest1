"""Locate the first trajectory difference in two independent primary
runs after the guard has tripped. The old trial is a reference only."""
from 进度 import *
from 封存 import sample
from 起点与独立整程 import diff
from 控制身份 import registered
def audit(v,t,prior):
    inputs=[];sources=[];slices=[]
    assert v!=prior
    for tag in (prior,v):
        p,g,o=paths(tag,t);meta=read(o/'登记.json');run=read(o/'整程.json')
        assert meta['from_tray'] and meta['program']==spec(tag)['root']
        assert run['registered']==sha(o/'登记.json') and run['record']==sha(p/'result.json')
        assert read(o/'原生复核.json')['manifest']==sha(p/'manifest.json')
        states=read(p/'manifest.json')
        for z in ('events','forces','datum'):
            k='finish/trajectory.csv.'+z;assert states[k]==sha(p/k)
        event=lines(p/'finish/trajectory.csv.events')
        levels=[dict(j=int(e['index']),step=int(e['step']),event=int(e['event']),risk_N=float(e['fast_N'])) for e in event]
        phases=[x for x in lines(p/'finish/trajectory.csv.forces')if int(x['index'])>=0]
        ends=np.cumsum([int(q['steps'])for q in phases]);indices=[int(q['index'])for q in phases]
        assert ends[-1]==run['steps_7680']
        slices.append((ends,indices))
        inputs.append([meta[key]for key in ('lab','case','quality','task','motion','scene','recipe','rig','harness','contact','assessment')])
        z=read(o/'接触分解.json')
        lifts=[]
        for r in z['records']:
            if not levels or r['index']<levels[0]['j'] or r['mode']!=6:continue
            lifts.append(dict(action=r['index'],ring_deg=r['relative_deg'],advance_mm=r['advance_mm'],
                              peak_N=r['hand_peak_N'],max_stop_N=r['max_stop'],torque100_Nm=r['torque100_Nm']))
        hands=lines(p/'finish/trajectory.csv.datum')
        after=[dict(j=int(r['index']),operating_mm=float(r['operating']),success=int(r['success'])) for r in hands
           if levels and int(r['index'])>=levels[0]['j']]
        sources.append(dict(locked=meta['program'],controller=registered(tag),grade=sha(o/'整程.json'),
            contact=sha(o/'接触分解.json'),original=run['original'],first_touch=run['first_seat'],
            log=states['finish/trajectory.csv.events'],events=levels,turns=lifts,subsequent_taps=after,
            step_count=int(ends[-1]),from_tray=meta['from_tray']))
    assert inputs[0]==inputs[1]
    def where(branch,n):
        e,a=slices[branch];k=int(e.searchsorted(n,side='right'))
        return a[k]if k<len(a) else None
    same={}
    for name,w,hop in [('监测/2.f64',22,1),('主试/finish/trajectory.csv.guard',78,32),
        ('主试/finish/trajectory.csv.sensing',14,32),('主试/finish/m2_steps.f64',18,1),
        ('主试/finish/trajectory.csv.poses',31,1),('主试/finish/trajectory.csv.mesh',4,1)]:
        a,b=[sample(tag,t,name,w)for tag in (prior,v)]
        n=diff(a,b)
        digest=hashlib.sha256(memoryview(a[:n])).hexdigest()
        assert digest==hashlib.sha256(memoryview(b[:n])).hexdigest()
        same[name]=dict(rows=n,hop=hop,digest=digest,first_old=where(0,n*hop),first_new=where(1,n*hop))
        del a,b
    eq=min(row['rows']*row['hop'] for row in same.values())
    same_events=[q for q in sources[0]['events'] if q['step']<=eq]
    assert same_events==[q for q in sources[1]['events'] if q['step']<=eq]
    a=dict(trial=t,old=prior,new=v,source=sha(Path(__file__)),prior_and_rerun=sources,common=same,
          overlap_all_steps=eq,common_events=same_events,not_graded=True)
    write(paths(v,t)[2]/('复位整程-'+prior+'.json'),a)
    print(v,t,eq,[(x['first_old'],x['first_new'])for x in same.values()],same_events)
if __name__=='__main__':assert __debug__;audit(*sys.argv[1:])
