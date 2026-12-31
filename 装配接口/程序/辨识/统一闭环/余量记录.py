"""Summarise the measured workstation headroom of a batch of completed
primary runs. No absolute user paths, individual process IDs or raw archives."""
from 支点 import *
import datetime,statistics
def run(u,v):
    root=u/v;d=BASE.parent/v
    entries=[];times=[]
    for x in read(d/'统一登记.json')['cases']:
        t=x['tag'];f=root/(t+'.resource.jsonl')
        data=[json.loads(s)for s in f.read_text().splitlines()];z=read(d/'地面/整程'/(t+'.json'))
        whole=root/'新策略/联试整程/整程'/t
        assert sha(whole/'manifest.json')==z['receipt']['trial_manifest']
        assert all(row['disk']>300. for row in data)
        a=[y['elapsed']for y in data]
        utc=[datetime.datetime.fromisoformat(q['utc'])for q in data];times.extend(utc)
        assert len(data)>3 and all(p<q for p,q in zip(a,a[1:]))
        entries.append(dict(case=t,monitor=sha(f),evidence=sha(d/'地面/整程'/(t+'.json')),
          rows=len(data),earliest_utc=data[0]['utc'],latest_utc=data[-1]['utc'],
          span_seconds=a[-1]-a[0],max_interval_s=max(q-p for p,q in zip(a,a[1:])),
          min_free_GiB=min(y['disk']for y in data),min_available_ram_GiB=min(y['memory']for y in data),
          simulator_seconds=z['elapsed'],grader=z['grade']))
    doc=dict(version=v,report=sha(Path(__file__)),recorder=sha(HERE/'余量运行.py'),observations=entries,
       scope='Samples during the primary runs only. Excludes additional offline verification and long hold. The last interval after each sample is not included.',
       measured_span=(max(times)-min(times)).total_seconds(),wall_period_s=max(k['max_interval_s']for k in entries),
       minimum_free_GiB=min(k['min_free_GiB']for k in entries),minimum_ram_GiB=min(k['min_available_ram_GiB']for k in entries))
    write(d/'余量记录.json',doc)
    print(v,round(doc['measured_span']/60,1),round(doc['minimum_free_GiB'],3),round(doc['minimum_ram_GiB'],3))
if __name__=='__main__':assert __debug__;run(Path(sys.argv[1]).resolve(),sys.argv[2])
