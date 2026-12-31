"""Compare three independently executed checks at the same saved grip.
One pair changed the main motion, the next pair changed only the test.
The solver diagnostics remain post-hoc. No opening is equated with success.
"""
import sys,json,csv,math,hashlib
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
from 槽边传力 import sha,table,data,read
from 整段复核 import latch
from 止口复算 import assess
from 双侧余隙 import test
from 开手光学 import associate
def samples(p,key,w):
    n=sum(int(t['steps'])for t in table(p/'trace.csv.forces')if 0<=int(t['index'])<253)
    a=data(p/key,w)
    return a[a[:,1]>=253]if w in [78,14]else a[n:]
def pair(x,y):
    d={}
    for name,w in [('2.f64',22),('trace.csv.poses',31),('trace.csv.guard',78),('trace.csv.sensing',14),('trace.csv.mesh',4),
              ('thread.f64',18),('pressure.f64',12),('bearing.f64',9)]:
        a,b=samples(x,name,w),samples(y,name,w);n=min(len(a),len(b))
        dif=np.flatnonzero(np.any(a[:n].view('<u8')!=b[:n].view('<u8'),axis=1))
        m=int(dif[0])if len(dif)else n
        d[name]=dict(shared=m,sha=hashlib.sha256(a[:m].tobytes()).hexdigest(),width=w)
        if name=='trace.csv.guard'and m<n:
            d[name].update(first_action=int(a[m,1]),common_input=bool(np.array_equal(a[m,:43],b[m,:43])))
    return d
def describe(r,parent):
    a=read(r/'receipt.json');testlog=read(r/'run.json')
    assert not a['scored'] and not testlog['warnings'] and a['build']==sha(r.parent/'build.json')
    limbs=table(r/'trace.csv.forces');moves={int(q['index']):q for q in limbs}
    q=table(r/'trace.csv.regrasp')
    cap=[json.loads(y)for y in (r/'camera/optics.jsonl').read_text().splitlines()]
    for c in cap:
        old,clear,compatible=test(c['evidence'],c['depth_step'])
        assert (old,clear,compatible)==(c['prior'],c['clear'],c['compatible'])
    line=associate(cap,q,limbs)
    opening,=[x for x in q if x['open']=='258']
    proof,=[x for x in table(r/'trace.csv.reserve')if int(x['index'])==255]
    votes,=[x for x in table(r/'trace.csv.qualification')if int(x['turn'])==253]
    window=latch(r,253)
    assert window['flange_steps']==0
    final=None
    if -1 in moves:
        assert opening['release']=='1'and table(r/'trace.csv.departure')[-1]['observed']=='CLEAR'
        final=assess(parent,r)
    record={}
    g=samples(r,'trace.csv.guard',78)
    for i in range(253,259):
        row=moves[i];h=g[g[:,1]==i];b=(h[:,3]<=2.5)if i==255 else np.ones(len(h),bool)
        record[i]=dict(steps=int(row['steps']),depth_mm=float(row['depth1']),stop_min_N=float(row['min_stop']),
          stop_max_N=float(row['max_stop']),actual_deg=math.degrees(float(row['spin1'])-float(row['spin0'])),
          radial_observed_range_N=[float(h[b,77].min()),float(h[b,77].max())])
    return dict(receipt=sha(r/'receipt.json'),run=testlog['decision'],actuators=sha(r/'trace.csv.guard'),station=sha(r/'trace.csv.at_253'),
         data=sha(r/'trace.csv.forces'),stages=record,peak_N=window['peak_finger_F123_N'],timed_N=window['mean_peak'],
         first_open=opening,analysis=votes,pulse=proof,alarms=table(r/'trace.csv.events'),images=line,held=final,
         mechanical=bool(final and final['observation']),last_depth_mm=float(limbs[-1]['depth1']))
def main(d,v):
    tag='A_L09';parts=[d/k/'A'/tag for k in ('重新取证','低载复证','保持夹持')]
    ref=d/'定心整程/整程'/tag;records=[describe(f,ref)for f in parts]
    assert len(set(y['station']for y in records))==1
    one=pair(parts[0],parts[1]);two=pair(parts[1],parts[2])
    n=sum(records[1]['stages'][j]['steps']for j in [253,254])
    assert all(k['shared']>=n for k in two.values()if k['width']not in (78,14))
    assert two['trace.csv.guard']['first_action']==255 and two['trace.csv.guard']['common_input']
    print('unchanged through coast',n)
    for r in records:
        print(r['run'],round(max(r['peak_N']),3),r['stages'][258]['stop_min_N'],r['first_open']['work'],r['first_open']['release'],r['mechanical'])
    out=dict(code=sha(Path(__file__)),source=[sha(v/'余隙'/f)for f in ('候选收尾.json','低载登记.json','保持登记.json')],
         programs={f:sha(here/f)for f in ['开手光学.py','双侧余隙.py','止口复算.py','整段复核.py']},same_start=records[0]['station'],
         scored=False,tray=False,records=records,changes=[one,two],through_coast=n)
    (v/'余隙/最后一抓.json').write_text(json.dumps(out,indent=1,ensure_ascii=False,allow_nan=False,default=lambda x:x.item())+'\n')
if __name__=='__main__':assert __debug__;main(*map(Path,sys.argv[1:3]))
