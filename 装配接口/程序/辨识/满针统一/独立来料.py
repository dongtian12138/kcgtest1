"""Predeclare a held-out environmental draw before observing its layout.
Read the old trial *identifiers*, never their outcomes, progress or poses.
The L duty and hardware are unchanged. This is separate from the 32 L rows."""
from 公用 import *
import re
frozen=O/'独立来料.json'
templates={f'C_H{i:02d}':f'C_L{20+i:02d}' for i in range(1,5)}
def before():
    bag=set()
    n=0
    for base,subs,files in os.walk(WS):
        subs[:]=[d for d in subs if d not in {'.git','.venv','__pycache__','node_modules'}]
        if 'input.json'not in files:continue
        f=Path(base)/'input.json'
        if f.is_symlink() or f.stat().st_size>1048576:continue
        try:q=read(f)
        except (ValueError,OSError):continue
        if isinstance(q,dict):
            scene=q.get('scene')
            if isinstance(scene,dict)and type(scene.get('id')) is int:
                n+=1;bag.add(scene['id'])
    file=WS/'kcgtest1_复现资料/完整装配/记录与程序.csv'
    saved=set()
    with file.open(encoding='utf-8-sig')as src:
        for z in csv.DictReader(src):
            numbers=re.findall(r'(?<![0-9])([0-9]{1,4})(?![0-9])',z['name'])
            saved.update(int(i) for i in numbers)
    m2=set(range(1840,1848))|set(range(1960,1966))
    named={int(x['id'])for x in read(L/'baseline.json')['cases'].values()}
    a=bag|saved|m2|named
    return dict(raw_inputs=n,raw_ids=sorted(bag),archive=sha(file),archive_labels=sorted(saved),
        calibration=sorted(m2),l=sorted(named),excluded=sorted(i for i in a if 0<=i<2048))
def index(h,excluded):
    # Predeclared selection, independent of the controller and of the
    # pose generator. Neither controller nor observer sees this identifier.
    allowed=set(range(2048))-set(excluded)
    return min(allowed,key=lambda i:hashlib.sha256((h+'|'+str(i)).encode('ascii')).digest())
def plan():
    assert not frozen.exists()
    s=before();base=sha(published('P69')/'model_provenance.json')
    chosen=index(base,s['excluded']);assert chosen not in s['excluded']
    labs=read(O/'P69/配对条件.json')['matrix']
    group=[dict(template=a['label'],test=t,condition=a['quality'],lab=a['lab'],noise=a['noise'],instruction=a['instruction'],
                base=a['baseline'],family='edge',preset=a['preset'])for t,k in templates.items() for a in labs if a['label']==k]
    assert len(group)==4 and all(r['preset']['half_arc_deg']==39 for r in group)
    z=dict(planned_utc=now(),method=sha(Path(__file__)),supplemental=True,participates_in_L_matrix=False,
        selected=chosen,from_provenance=base,inventory=s,settings=group)
    write(frozen,z)
    print(nice(z))
def nice(z):
    return z['inventory']['raw_inputs'],len(z['inventory']['excluded']),z['selected'],sha(frozen)
def verify():
    z=read(frozen)
    assert z['selected']==index(z['from_provenance'],z['inventory']['excluded'])
    assert z['from_provenance']==sha(published('P69')/'model_provenance.json')
    assert [x['test']for x in z['settings']]==list(templates)
    assert z['supplemental']and not z['participates_in_L_matrix']
    return z
def supply(t):
    z=verify()
    ref=templates[t]
    tag=next(a for a in z['settings'] if a['test']==t)
    assert tag['template']==ref and tag['family']=='edge'
    return ref,dict(id=z['selected'],supply='edge'),tag
def target_from(v,t,baseline):
    # The original L trial is strictly a source for the hardware, initial
    # supply distribution, measurement protocol and command envelope.
    tag,c,expected=supply(t);r,cfg,b,old=baseline(v,tag)
    assert b['supply']==c['supply'] and b['id']!=c['id']
    assert r['original']==expected['base'] and r['task']==expected['preset'] and r['lab']==expected['lab']
    z=verify();r['scene']=dict(r['scene'],id=c['id'])
    r.update(experiment=t,case=str(c['id'])+'_edge',source_profile=tag,extra_draw=sha(frozen),adapter=sha(Path(__file__)))
    assert spec(v)['baseline']==z['from_provenance']
    return r,cfg,c,old
if __name__=='__main__':
    assert __debug__
    if sys.argv[1]=='plan':plan()
    elif sys.argv[1]=='verify':print(nice(verify()))
    else:raise ValueError('expected plan or verify')
