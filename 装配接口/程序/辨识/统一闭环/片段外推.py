"""Does a diagnostic begun at first upper-land turn predict the fresh
trajectory? Compare raw data at their native clocks; never splice, score,
or supply a checkpoint. A different trajectory is reported as such."""
from 支点 import *
def region(path,offset,amount):
    if not path.is_file():return None
    if path.stat().st_size<offset+amount:return None
    h=hashlib.sha256()
    with path.open('rb')as f:
        f.seek(offset);n=amount
        while n:
            a=f.read(min(n,1024**2));assert len(a)
            h.update(a);n-=len(a)
    return h.hexdigest()
def prior(name):
    root=OUT/'同握反证/G11'
    found=[q for q in root.glob('*/'+name+'_*.json')if q.parent.name in ('stroke','proportional')and '登记'not in q.name]
    if not found:return
    f,=found
    y=read(f);assert not y['scored']
    entry=f.with_name(f.stem+'_登记.json');e=read(entry)
    assert y['source']==sha(entry) and y['initial']==e['selection'] and not e['scored']
    h=y['initial'];assert h['tag']==name
    change=None
    if f.parent.name=='proportional':
        alt=OUT/'程序触发/同握反证/G11/proportional'/f.name
        ctl=read(alt)
        assert ctl['raw']==y['streams']['trace.csv.sensing']
        change=ctl['command_candidates']
    return f,y,change
def compare(u,v,name,finish):
    root=BASE.parent/v
    p=u/v/'新策略/联试整程/整程'/name;d=p/'finish'
    pre=prior(name)
    if not pre:
        assert not finish
        return
    f,y,change=pre
    h=y['initial'];a=h['stage'];offset=h['offset'];n=y['full_steps']
    file=d/('trajectory.csv.at_'+str(a))
    assert offset%32==0 and y['first_step']==offset+32
    if finish:
        full=root/'地面/整程'/(name+'.json');trial=read(full)
        assert sha(p/'manifest.json')==trial['receipt']['trial_manifest']
        assert not read(p/'input.json')['branch']
    matched={}
    for src,out,w,stride in [('trace.csv.guard',d/'trajectory.csv.guard',78,32),
                            ('trace.csv.sensing',d/'trajectory.csv.sensing',14,32),
                            ('thread.f64',d/'m2_steps.f64',18,1),
                            ('2.f64',p.with_name(name+'-meter')/'2.f64',22,1)]:
        q=region(out,w*8*(offset//stride),w*8*(n//stride))
        matched[src]=dict(preview=y['streams'][src],fresh=q,identical=bool(q==y['streams'][src]))
    station=sha(file)if file.exists() else None
    print(name,f.parent.name,a,offset,n,'start',('pending'if station is None and not finish else station==h['station']),'identical channels',
          sum(r['identical']for r in matched.values()),'available',sum(bool(r['fresh'])for r in matched.values()))
    if finish:
        k=root/'地面/片段外推'/(name+'.json')
        write(k,dict(study=v,case=name,main=sha(full),registration=sha(root/'统一登记.json'),method=sha(Path(__file__)),
            diagnostic=sha(f),version=f.parent.name,offset=offset,turn=a,num_steps=n,score=False,
            actual_station=station,preview_station=h['station'],possible_changes=change,channels=matched,
            final_observation=trial['mechanical_observation'],preview_observation=y['hold3'],
            note='Full trial was run from tray. Compare only the historical position and sampled suffix. Equality of records cannot be used to combine different trials.'))
def audit(v,name):
    t=BASE.parent/v;fs=t/'地面';key=name+'.json'
    row=read(fs/'片段外推'/key)
    p,h,d=prior(name)
    assert row['registration']==sha(t/'统一登记.json')and row['main']==sha(fs/'整程'/key)
    assert row['diagnostic']==sha(p)and row['method']==sha(Path(__file__))and not row['score']
    assert row['offset']==h['initial']['offset']and row['turn']==h['initial']['stage']
    assert row['num_steps']==h['full_steps']and row['preview_station']==h['initial']['station']
    assert row['case']==name and row['study']==v and row['possible_changes']==d
    assert row['preview_observation']==h['hold3'] and row['version']==p.parent.name
    assert row['final_observation']==read(fs/'整程'/key)['mechanical_observation']
    assert set(row['channels'])=={'trace.csv.guard','trace.csv.sensing','thread.f64','2.f64'}
    for key,z in row['channels'].items():
        assert z['preview']==h['streams'][key] and (z['fresh']==z['preview'])==z['identical']
    return row

if __name__=='__main__':
    assert __debug__;u=Path(sys.argv[1]).resolve();v=sys.argv[2]
    if len(sys.argv)==4:compare(u,v,sys.argv[3],True)
    else:
        for k in read(BASE.parent/v/'统一登记.json')['cases']:compare(u,v,k['tag'],False)
