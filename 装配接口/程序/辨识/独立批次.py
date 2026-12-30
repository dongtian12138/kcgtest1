"""Pair a completed earlier diagnostic and a registered TE run.
The only changed model file is the independent, post-motion clearance
envelope. Account for clock times and source receipts explicitly.
"""
from pathlib import Path
import os,hashlib,csv,json,sys,argparse
from 整程 import read,sha
def compare(before,actual,report):
    assert before.name.startswith('TE_')and before.name==actual.name
    recorded=[read(d/'manifest.json')for d in (before,actual)]
    x,y=recorded
    assert set(x)==set(y)
    for d,m in zip((before,actual),recorded):
        for f,h in m.items():assert sha(d/f)==h,f
    changed=[k for k in x if x[k]!=y[k]]
    known=['input.json','pickup/prefix.json','pickup/index.json','pickup/history.csv','prefix-lock.json','start/start.json','finish/end.json']
    assert set(changed).issubset(known),changed
    a,b=[read(f/'input.json')for f in (before,actual)]
    assert set(a['source'])==set(b['source'])
    delta=[k for k in a['source']if a['source'][k]!=b['source'][k]]
    assert delta==['twin/clearance.py']
    for w in [a,b]:w.pop('source')
    assert a==b and not a['from_grasp']and not a['reuse']
    def table(d):
        with (d/'pickup/history.csv').open()as fp:rows=list(csv.DictReader(fp))
        for r in rows:r.pop('wall')
        return rows
    assert table(before)==table(actual)
    for k in ['pickup/prefix.json','start/start.json','finish/end.json']:
        if k not in x:continue
        loaded=[read(q/k)for q in [before,actual]]
        for d,r in zip([before,actual],loaded):
            if k=='pickup/prefix.json':r.pop('seconds')
            elif k=='start/start.json':r['log'].pop('wall_s');r.pop('prefix')
            elif k=='finish/end.json':r.pop('wall')
        assert loaded[0]==loaded[1],k
    assert sha(before/'result.json')==sha(actual/'result.json')
    a,b=[d.with_name(d.name+'-meter')for d in (before,actual)]
    extras={}
    for k in ['0.f64','1.f64','2.f64','pressure.f64','separation.f64','range.csv']:
        if not((a/k).exists()or (b/k).exists()):continue
        assert sha(a/k)==sha(b/k),k;extras[k]=sha(a/k)
    equal={k:h for k,h in x.items()if h==y[k]}
    meta=dict(trial=actual.name,program=sha(Path(__file__)),models=[read(q/'registration.json')['model']for q in (a,b)],
        source_diff=delta,raw_count=len(x),identical_count=len(equal),identical=equal,not_identical=changed,observer_streams=extras,
        controller_grade=read(actual/'result.json')['outcome'],result_sha=sha(actual/'result.json'),
        method='Compared all stored solver, action, load, harness and recorded observation streams. Omitted timing, provenance and container hashes only from the separate semantic comparison.')
    report.mkdir(exist_ok=True,parents=True)
    (report/(actual.name+'.json')).write_text(json.dumps(meta,ensure_ascii=False,allow_nan=False,indent=1)+'\n')
    print(actual.name,len(equal),len(x),len(extras),meta['controller_grade'])
if __name__=='__main__':
    if not __debug__:raise SystemExit('do not disable checks')
    x=argparse.ArgumentParser(description=__doc__)
    for n in ('old','new','out'):x.add_argument(n,type=Path)
    a=x.parse_args();compare(a.old,a.new,a.out)
