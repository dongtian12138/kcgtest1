"""A prior isolated suffix is a prediction. Compare it with a fresh complete
trial, retaining both independently. A mismatch must never be called a pass."""
from pathlib import Path
import sys
from 比对实参 import report,read,sha,write
from 保护回读 import sample,data_hash
from 指令与驱动 import table
def check(U,version='V10',tag='A_L05'):
    e=U/version/'新策略/联试整程';t=e/'整程'/tag;bench=U/'同握/V8'/tag/'ordered/记录'
    q=report/'V8/同握'/tag;h=read(q/'顺序登记.json')
    code=report/version/'地面/整程'/(tag+'.json');x=read(code)
    assert sha(t/'manifest.json')==x['receipt']['trial_manifest']
    assert not any(read(t/'input.json')[k]for k in ['reuse','parent','branch','from_grasp'])
    assert read(q/'顺序结果.json')['decision']['receipt']==sha(bench/'receipt.json')
    at=h['station']
    stats=table(t/'finish/trajectory.csv.forces');offset=sum(int(r['steps'])for r in stats if 0<=int(r['index'])<at)
    start=read(q/'顺序前缀.json');assert start['first_step']==offset
    p,head=x['receipt']['late'],round(float(stats[0]['t0'])*1920)
    record={}
    cold=U/version/'冷存'/tag/'索引.json'
    for first,last,w,stride in [('2.f64','2.f64',22,1),('pressure.f64','pressure.f64',12,1),('bearing.f64','bearing.f64',9,1),
            ('thread.f64','finish/m2_steps.f64',18,1),('trace.csv.poses','finish/trajectory.csv.poses',31,1),
            ('trace.csv.mesh','finish/trajectory.csv.mesh',4,1),('trace.csv.sensing','finish/trajectory.csv.sensing',14,32),
            ('trace.csv.guard','finish/trajectory.csv.guard',78,32)]:
        recorded=sample(bench/first,bench/'冷存索引.json',first,w)
        folder=t if '/'in last else t.with_name(tag+'-meter')
        full=sample(folder/last,cold,('主试/'if '/'in last else '监测/')+last,w)
        subs=full[offset//stride+(head if last=='bearing.f64'else 0):]
        assert len(subs)==p//stride-offset//stride
        record[first]=dict(local=len(recorded),fresh=len(subs),local_sha=data_hash(recorded),fresh_sha=data_hash(subs),
                          equal=len(subs)==len(recorded)and data_hash(recorded)==data_hash(subs))
        del full,subs,recorded
    state=sha(t/('finish/trajectory.csv.at_'+str(at)))
    result=dict(v=version,tag=tag,study=sha(code),local_receipt=sha(q/'顺序结果.json'),program=sha(Path(__file__)),
        checkpoint_equal=state==h['start'],checkpoint=state,independent=True,from_step=offset,steps=p-offset,
        equal=all(m['equal'] for m in record.values()),streams=record,scored=False)
    write(report/version/'独立起步'/(tag+'_同握回查.json'),result)
    print(version,tag,result['steps'],result['checkpoint_equal'],sum(t['equal']for t in record.values()),len(record))
if __name__=='__main__':assert __debug__;check(Path(sys.argv[1]))
