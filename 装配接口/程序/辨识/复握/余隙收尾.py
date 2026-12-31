"""Verify the actual outcome of the registered extra motion, including
negative termination and the last no-contact interval, if present."""
import sys,json,csv
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
from 槽边传力 import data,read,sha,table
from 整段复核 import latch
from 止口复算 import assess
from 双侧余隙 import test
from 开手光学 import associate
def verify(d,v):
    tag='A_L09';orig=d/'定心整程/整程'/tag;case=d/'重新取证/A'/tag
    p=v/'余隙';plan=read(p/'试验登记.json');first=read(p/'前序一致.json')
    receipt=read(case/'receipt.json');run=read(case/'run.json')
    assert not receipt['scored'] and not run['warnings']and receipt['source']==plan['source']==sha(orig/'manifest.json')
    assert first['plan']==sha(p/'试验登记.json')and receipt['build']==plan['control']
    votes=table(case/'trace.csv.regrasp');q=table(case/'trace.csv.forces');gap=table(case/'trace.csv.gap')
    assert len(votes)==len(gap)and votes[0]==first['decision_after']and sum(int(i['reacquire'])for i in gap)==1
    assert all(v['release']==t['permit']for v,t in zip(votes,gap))
    assert all(v['release']=='0' or (v['views']=='1'and v['valid']==v['balanced']==v['work']==v['repeat']=='1'and g['clear']=='0')for v,g in zip(votes,gap))
    captures=[json.loads(line)for line in (case/'camera/optics.jsonl').read_text().splitlines()]
    for r in captures:
        assert test(r['evidence'],r['depth_step'])==(r['prior'],r['clear'],r['compatible'])
        r['snapshot_sha']=sha(case/'camera'/('exposure_'+str(r['read'])+'.npz'))
    cams=associate(captures,votes,q)
    index={int(r['index']):r for r in q}
    stages=latch(case,223)
    stop=any(v['release']=='1'for v in votes)
    if stop:
        assert len(votes)>=3 and votes[-2]['turn']!='223'
        assert (case/'trace.csv.departure').is_file()
    final=None
    if -1 in index:
        assert stop and table(case/'trace.csv.departure')[-1]['observed']=='CLEAR'
        final=assess(orig,case)
    out=dict(tag=tag,scored=False,from_tray=False,intervention=sha(p/'前序一致.json'),source=sha(case/'receipt.json'),
        control=sha(case.parent/'build.json'),program=sha(Path(__file__)),guard=sha(here/'双侧余隙.py'),
        grip_record=sha(case/'trace.csv.regrasp'),stages=stages,decisions=votes,veto=gap,images=cams,primary=table(case/'trace.csv.pair'),
        ledger=sha(case/'trace.csv.forces'),alarms=table(case/'trace.csv.events'),permitted=stop,hold=final,result=run['decision'],
        release_verified=bool(final and final['observation']))
    (p/'候选收尾.json').write_text(json.dumps(out,indent=1,ensure_ascii=False,allow_nan=False,default=lambda r:r.item())+'\n')
    print(tag,run['decision'],stop,final and final['min_stop_N'],out['release_verified'],stages['peak_finger_F123_N'])
if __name__=='__main__':assert __debug__;verify(*map(Path,sys.argv[1:3]))
