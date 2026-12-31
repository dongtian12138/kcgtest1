"""Audit a freshly generated record against prior *independent* records.
The early rejection control is compared up to the veto, without looking
ahead in the compared trial. No output in this module is a motion input.
The three late intervals are independent checks with an overlap.
Usage: 复证同来料.py 新策略 验证/换抓 pickup|reference|entry|complete
"""
from pathlib import Path
import csv,sys,hashlib,json,lzma,zipfile,io
from contextlib import contextmanager
from itertools import islice
here=Path(__file__).resolve()
case='A_L09'
widths={'2.f64':22,'bearing.f64':9,'thread.f64':18,'pressure.f64':12,
    'trace.csv.poses':31,'trace.csv.guard':78,'trace.csv.sensing':14,'trace.csv.mesh':4}
def table(p):
    with p.open()as g:return list(csv.DictReader(g))
def read(f):return json.loads(f.read_text())
def sha(f):
    with f.open('rb')as g:return hashlib.file_digest(g,'sha256').hexdigest()
def write(f,x):
    f.parent.mkdir(parents=True,exist_ok=True)
    tmp=f.with_name(f.name+'.tmp')
    tmp.write_text(json.dumps(x,indent=1,ensure_ascii=False,allow_nan=False)+'\n');tmp.replace(f)
def filekey(k):
    if k=='thread.f64':return case+'/finish/m2_steps.f64'
    if k.startswith('trace.'):return case+'/finish/'+k.replace('trace.','trajectory.')
    return case+'-meter/'+k
def parts(f):
    rows=table(f);start={};end={};size=0
    for r in rows:
        i=int(r['index'])
        if i<0:continue
        assert i not in start
        start[i]=size;size+=int(r['steps']);end[i]=size
    return start,end,size
def chunks(g,size):
    h=hashlib.sha256()
    while size>0:
        b=g.read(min(size,1<<20))
        if not b:raise ValueError('truncated record')
        h.update(b);size-=len(b)
    return h.hexdigest()
def signature(g,k,a,b,pre):
    w=widths[k];div=32 if w in (78,14)else 1
    i=a//div+(pre if k=='bearing.f64'else 0);n=b//div-a//div
    if i:g.seek(i*w*8)
    return dict(offset=i,rows=n,columns=w,sha=chunks(g,n*w*8))
def arrays(p):
    with zipfile.ZipFile(p,'r')as z:
        assert len(z.namelist())==len(set(z.namelist()))
        return {k:hashlib.sha256(z.read(k)).hexdigest()for k in sorted(z.namelist())}
def npz_pair(a,b):
    x,y=arrays(a),arrays(b)
    return dict(n=len(x),archive=[sha(a),sha(b)],same_members=x==y,same_container=sha(a)==sha(b),
             changed=[k for k in set(x)|set(y) if x.get(k)!=y.get(k)],member_hash=hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest())
def get_input(a,b,base):
    x,y=read(a/'input.json'),read(b/'input.json')
    o=x.pop('source');n=y.pop('source')
    assert x==y and not any(x[k]for k in ['branch','reuse','from_grasp','entry_only','pickup_only','parent'])
    delta=sorted(k for k in set(o)|set(n)if o.get(k)!=n.get(k))
    assert delta==read(base/(case+'_登记.json'))['source_deltas']
    h,j=table(a/'pickup/history.csv'),table(b/'pickup/history.csv')
    clean=lambda v:[{k:u for k,u in x.items()if k!='wall'}for x in v]
    assert clean(h)==clean(j)
    data={k:npz_pair(a/'pickup'/k,b/'pickup'/k)for k in ['coordinates.npz','depth.npz','state.npz']}
    assert all(x['same_members']for x in data.values())and len(h)==data['coordinates.npz']['n']
    assert sha(a/'harness.json')==sha(b/'harness.json')
    return dict(stages=len(h),ignored=['wall'],pickup=data,changed_sources=delta,harness=sha(a/'harness.json'),
               stage_hash=hashlib.sha256(json.dumps(clean(j),sort_keys=True).encode()).hexdigest(),
               input_sha=[sha(r/'input.json')for r in (a,b)],same_physical_settings=True,no_state_reuse=True)
def check(d,v,mode):
    target=v/'联试验证';store=target/'同来料';old=d/'定心整程';cur=d/'联试整程'
    a=old/'整程'/case;b=cur/'整程'/case
    meta=dict(script=sha(here),registration=sha(target/(case+'_登记.json')),scored=False,tag=case)
    early=get_input(a,b,target)
    print('pickup',early['stages'],[q['n'] for q in early['pickup'].values()])
    if mode=='pickup':return
    prior=v/'定心验证/地面/整程'/(case+'.json')
    previous=read(prior);s0,e0,n0=parts(a/'finish/trajectory.csv.forces')
    pre=previous['steps']-n0
    assert n0==previous['receipt']['late']and previous['receipt']['trial_manifest']==sha(a/'manifest.json')
    anchor=d/'联试整程/前序原档.json'
    if mode=='reference':
        original=old/'原始流存档'/case;inv=read(original/'inventory.json')
        summary=read(a.with_name(case+'-meter')/'summary.json')
        items={}
        for k,w in widths.items():
            key=filekey(k);i=inv[key];p=original/(key+'.xz')
            assert i['archive']==sha(p)
            if key.startswith(case+'/'):assert read(a/'manifest.json')[key.split('/',1)[1]]==i['sha']
            if k=='2.f64':assert summary['stages']['finish']['file_sha256']==i['sha']
            if k=='bearing.f64':assert i['n']==w*8*(n0+pre)
            with lzma.open(p,'rb')as g:
                items[k]=dict(original=i['sha'],**signature(g,k,0,e0[228],pre))
            print('old through 228',k,items[k]['rows'],flush=True)
        write(anchor,dict(**meta,prior=sha(prior),prior_manifest=sha(a/'manifest.json'),streams=items,pre=pre,late_prefix=e0[228]))
        return
    assert mode in ('entry','complete')
    data={k:npz_pair(a/'start'/k,b/'start'/k)for k in ['tap.npz','packets.npz','carry.npz']}
    pairs={k:[sha(p/'start'/k)for p in (a,b)]for k in ['poses.npy','entry.csv','start.json']}
    for k in ['0.f64','1.f64']:
        i=read(old/'原始流存档'/case/'inventory.json')[case+'-meter/'+k]
        with (b.with_name(case+'-meter')/k).open('rb') as g:pairs[k]=[i['sha'],chunks(g,i['n'])]
    print('entry',{k:u['changed']for k,u in data.items()},[k for k,x in pairs.items()if x[0]!=x[1]])
    same=all(x['same_members']for x in data.values())and all(u==w for k,(u,w)in pairs.items()if k!='start.json')
    if mode=='entry':return
    rec=target/'地面/整程'/(case+'.json');t=read(rec)
    assert t['native_ok']and t['receipt']['trial_manifest']==sha(b/'manifest.json')
    s,e,n=parts(b/'finish/trajectory.csv.forces')
    assert n==t['receipt']['late']
    q=read(anchor);assert q['script']==sha(here)and q['prior']==sha(prior) and q['registration']==meta['registration']
    assert q['pre']==t['steps']-n==pre
    assert s0[223]==s[223] and e0[228]==e[228]==q['late_prefix']
    results={};notes=[]
    for group,i,u,loc in [('old',0,e[228],None),('retry',s[223],s[253],d/'重新取证/A/A_L09'),('load',s[253],n,d/'牵引分配/A/A_L09')]:
        streams={};info={}
        if loc:
            receipt=read(loc/'receipt.json');idx=receipt['station'];assert not receipt['scored']and idx in (223,253)and i==s[idx]
            la,lb,nl=parts(loc/'trace.csv.forces')
            info['episode_receipt']=sha(loc/'receipt.json')
            info['entry_match']=sha(loc/f'trace.csv.at_{idx}')==sha(b/f'finish/trajectory.csv.at_{idx}')
            assert (u-i)==(nl if idx==253 else la[253])
        for k in widths:
            with (cur/'整程'/filekey(k)).open('rb')as g:x=signature(g,k,i,u,pre)
            if not loc:y=q['streams'][k]['sha']
            else:
                with (loc/k).open('rb')as g:y=chunks(g,x['rows']*x['columns']*8)
            streams[k]=dict(**x,reference=y,equal=x['sha']==y)
            if x['sha']!=y:notes.append([group,k])
        results[group]=dict(**info,offset=i,exclusive=u,steps=u-i,streams=streams)
    camera=b.with_name(case+'-meter')/'camera'
    optics=[json.loads(r)for r in (camera/'optics.jsonl').read_text().splitlines()]
    shots={}
    for idx,p in [(228,a.with_name(case+'-meter')/'camera'),(258,d/'牵引分配/A/A_L09/camera')]:
        k=f'exposure_{idx}.npz';x=npz_pair(camera/k,p/k)
        source=read(p/'optics.jsonl');frozen=next(x for x in optics if x['clock']==source['clock'])
        shots[idx]=dict(**x,reference=sha(p/'optics.jsonl'),evidence_match=source['evidence']==frozen['evidence'],
            before=source['compatible'],after=frozen['compatible'],visible=frozen['clear'])
    equal=same and not notes and all(x.get('entry_match',True) for x in results.values())and all(
        x['n']==6 and x['same_members']and x['evidence_match'] for x in shots.values())
    print('same',equal,'mismatches',notes)
    out=dict(**meta,trial=sha(rec),prior=sha(prior),early=early,up_to_search=pre,entry_files=pairs,entry_arrays=data,
            comparison=results,photos=shots,recording=sha(camera/'optics.jsonl'),all_physical_equal=equal,
            same_input_development_only=True,count_overlapping_windows_once=True,no_concatenation=True)
    write(store/(case+'.json'),out)
if __name__=='__main__':assert __debug__;check(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
