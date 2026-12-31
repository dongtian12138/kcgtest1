"""Select new A cases by the existing L table order, without consulting
their outcomes. Record the selection before the three development cases end.
These are extra registered supply distributions, not a statistical guarantee.
"""
from pathlib import Path
import sys,csv,json,datetime
from 比对实参 import sha,read,report
def pick(L):
    with (L/'结果/逐次核验摘要.csv').open(encoding='utf-8-sig')as f:
        # Only the four public identification fields are consumed.
        jobs=sorted({tuple(r[:4])for r in csv.reader(f)if r[1:3]==['地面','原条件']})
    meta=read(L/'baseline.json')['cases']
    answer=[]
    for family in ['edge','local']:
        i,l,q,k=next(r for r in jobs if meta[r[-1]]['supply']==family)
        b=L/'辨识/运行'/l/q/k
        candidate=read(b/'input.json')
        assert candidate['scene']['id']==meta[k]['id'] and candidate['scene']['condition']=='standard'
        answer.append(dict(tag='A_L'+i,family=family,key=k,cell=candidate['settings']['cell'],input=sha(b/'input.json'),wire=sha(b/'harness.json')))
    return answer
def register(L,U):
    f=report/'追加顺序.json'
    a=dict(registered=datetime.datetime.now(datetime.timezone.utc).isoformat(),code=sha(Path(__file__)),order=pick(L),
        sampled='first standard ground case of each remaining supply family in L order',
        scope='only after the same control passes the three primary mechanical assemblies. No use for selecting their per-case parameters.',
        source=sha(L/'baseline.json'),registration=sha(L/'辨识/登记.json'),main=sha(report/'V8/统一登记.json'),
        timing='before physical decisions for the V8 triplet. Not an unseen connector shape or a hardware trial.')
    if f.exists():assert read(f)==dict(a,registered=read(f)['registered'])
    else:
        assert not list((report/'V8/地面/整程').glob('*.json'))
        assert not list((U/'V8/新策略/联试整程/整程').glob('*/result.json'))
        with f.open('x')as o:json.dump(a,o,ensure_ascii=False,indent=1);o.write('\n')
    print([p['key'] for p in a['order']])
if __name__=='__main__':assert __debug__;register(*map(Path,sys.argv[1:3]))
