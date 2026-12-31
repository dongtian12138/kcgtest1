"""Bounded load proof and independent post-release checks. Not a fresh run."""
from pathlib import Path
import sys,math,json
from 末抓对照 import pair,describe,read,table,sha
def record(d,v):
    tag='A_L09';p=d/'牵引分配/A'/tag;r=d/'定心整程/整程'/tag;parent=d/'保持夹持/A'/tag
    b=read(p.parent/'build.json');out=v/'余隙';plan=read(out/'牵引登记.json')
    assert plan['version']==sha(Path(__file__).with_name('牵引分配.py'))==b['pulse_budget']
    assert plan['origin']==sha(out/'最后一抓.json') and plan['build']==sha(p.parent/'build.json')
    a=describe(p,r);matches=pair(parent,p)
    ledger=table(parent/'trace.csv.forces');total=sum(int(q['steps'])for q in ledger if int(q['index'])in (253,254))
    assert total==19443 and all(x['shared']>=total for x in matches.values()if x['width']not in (14,78))
    assert matches['trace.csv.guard']['common_input']and matches['trace.csv.guard']['first_action']==255
    assert a['station']==sha(parent/'trace.csv.at_253')==read(out/'最后一抓.json')['same_start']
    re=read(out/'候选收尾.json');renew,candidate=re['veto'][:2]
    assert renew['reacquire']=='1'and renew['open']=='228'
    assert candidate['open']=='243'and re['decisions'][1]['turn']=='238'
    assert re['decisions'][1]['original']=='1'and re['decisions'][1]['repeat']==re['decisions'][1]['release']=='0'
    assert a['first_open']['turn']=='253' and a['first_open']['repeat']=='1'
    doc=dict(code=sha(Path(__file__)),prior=plan['origin'],registration=sha(out/'牵引登记.json'),through=total,
      prefix=matches,analysis=sha(Path(__file__).with_name('末抓对照.py')),scored=False,tray=False,released=a['first_open']['release']=='1',
      reset=renew,new_candidate=candidate,record=a)
    (out/'牵引复核.json').write_text(json.dumps(doc,indent=1,allow_nan=False,default=lambda x:x.item())+'\n')
    print(doc['released'],a['mechanical'],a['peak_N'],a['held']and a['held']['min_stop_N'],a['held']and a['held']['min_thread_N'])
if __name__=='__main__':assert __debug__;record(*map(Path,sys.argv[1:3]))
