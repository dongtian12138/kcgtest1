"""Check peak localization in the fourteen preselected physical intervals.
The original observer is preserved. Report the entire interval, the
preselected burst without the 6 ms padding, and the one-step boundary
sensitivity. These are numerical controls, not replacement measurements."""
import sys,math,json
from pathlib import Path
import numpy as np
from 槽边传力 import read,sha
def check(e,o):
    f=o/'峰段核查';g=read(f/'汇总.json');d=read(f/'范围.json');pad=d['pad']
    firsts=[];stats=[]
    for i,k in enumerate(d['levels']):
        items=[]
        for plan in d['windows']:
            h=f/('区间%d.json'%plan['begin']);t=read(h)
            assert sha(h)==g['intervals'][h.name] and t['levels'][i]['factor']==k
            sub=e/'全部峰段'/str(t['entry'])/str(t['begin']-t['origin'])/str(k)/'2.f64'
            assert sha(sub)==t['levels'][i]['force']
            y=np.memmap(sub,'<f8',mode='r').reshape(-1,22)[:,[19,13,7]]
            assert y.max(0).tolist()==t['levels'][i]['peak']
            s=int(y.max(1).argmax());start=s<k
            items.append(dict(target=h.name,first_step=start,where_us=(s+1)*1.e6/(k*7680),
                    at_restart=y[:k].max(0).tolist(),after_one=y[k:].max(0).tolist(),burst=y[pad*k:-pad*k].max(0).tolist(),
                    no_first_ms=float((y[k:].max(1)>30.).sum()*1000./(7680*k))))
        stats.append(dict(factor=k,peaks_at_boundary=sum(x['first_step']for x in items),
             after_one=np.max([x['after_one']for x in items],axis=0).tolist(),no_first_ms=sum(x['no_first_ms']for x in items),
             in_cluster=np.max([x['burst']for x in items],axis=0).tolist(),items=items))
    out=dict(scored=False,post_hoc=True,original_preserved=True,source=sha(Path(__file__)),summary=sha(f/'汇总.json'),
        tick_s=1./7680.,pre_and_post_ticks=pad,levels=stats)
    (f/'起点诊断.json').write_text(json.dumps(out,indent=1,allow_nan=False,ensure_ascii=False)+'\n')
    for t in stats:print(t['factor'],t['peaks_at_boundary'],t['in_cluster'])
if __name__=='__main__':assert __debug__;check(*[Path(p)for p in sys.argv[1:3]])
