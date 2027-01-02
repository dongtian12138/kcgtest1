"""Aggregate sensor-only experiments within one immutable controller.
No pass/fail inference from predictor residuals or trigger statistics."""
from 进度 import *
def summarize(v,ids):
    entries=[]
    assert len(ids)==len(set(ids)) and all(t.startswith('C_L')for t in ids)
    for t in ids:
        p,g,o=paths(v,t)
        a=read(o/'观测时差.json');b=read(o/'合力采样对照.json')
        assert a['from_input']==sha(o/'合力采样对照.json') and b['source']==sha(o/'指力口径.json')
        assert a['matched_risk_max_abs_N']<1.e-8 and not a['intervention']
        assert read(o/'登记.json')['program']==spec(v)['root']
        entries.append((t,a,b))
    out=[]
    for k in range(3):
        items=[a['performance'][k]for _,a,b in entries]
        assert len({x['name']for x in items})==1
        cols=['exposures_over_30','flagged','both','false_flags','under_by_3','contact_count']
        q={key:sum(x[key]for x in items) for key in cols}
        q['name']=items[0]['name']
        for name,key in [('mae','contact_count'),('peak_mae','exposures_over_30')]:
            q[name]=sum((x[name] or 0.)*x[key]for x in items)/max(1,q[key])
        out.append(q)
    allf=[x for t,a,b in entries for x in b['digits']]
    totals={k:sum(x[k] for x in allf)for k in ('intervals','between_ticks','sum_over_ms','no_tick_over_ms','subpacket_ms')}
    record=dict(v=v,root=spec(v)['root'],trials=ids,sensor_packets=sum(a['packets'] for _,a,b in entries),
        flags=out,physical_segments=totals,signals={t:sha(O/v/'记录'/t/'观测时差.json')for t in ids},
        independent_episodes=False,scored=False,aggregator=sha(Path(__file__)))
    write(O/v/'采样误差汇总.json',record)
    print(record['sensor_packets'],totals)
    for a in out:print(a['name'],a['both'],a['false_flags'],a['under_by_3'],round(a['mae'],3),round(a['peak_mae'],3))
if __name__=='__main__':assert __debug__;summarize(sys.argv[1],sys.argv[2:])
