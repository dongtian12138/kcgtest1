"""Verify the 720 release packets and 23,040 physical records in every
*diagnostic* that reached a withdrawal. No addition to whole-run counts."""
from pathlib import Path
from 比对实参 import report,read,write,sha
from 指令与驱动 import table
from 保护回读 import sample,data_hash
import sys,numpy as np
def check(U,v,tag,key):
    p=U/'同握'/v/tag/key/'记录';d=report/v/'同握'/tag
    row=d/('顺序结果.json'if key=='ordered'else '同起点记录.json')
    source=read(row);a=source['decision']if key=='ordered'else source['trials'][key]
    assert a['authorized']and len(a['departure'])==1
    f=p/'trace.csv.departure';r,=table(f)
    assert r==a['departure'][0]and r['observed']=='CLEAR'and int(r['packets'])==720
    assert float(r['min_motion_mm'])>=float(r['withdrawal_mm'])>0.
    w=p/'冷存索引.json';x=sample(p/'thread.f64',w,'thread.f64',18);y=sample(p/'2.f64',w,'2.f64',22)
    assert data_hash(x)==a['thread']and data_hash(y)==a['trace']
    n=23040;z=x[-n:];g=y[-n:];assert len(z)==len(g)==n
    wire=p/'cable_hand.f64';assert wire.stat().st_size%320==0
    c=np.fromfile(wire,'<f8').reshape(-1,40)
    hand=int((g[:,[4,10,16]].max(1)>0.).sum());fix=int((g[:,[9,15,21]].max(1)>0.).sum())
    count=int((c[:,0]>=g[0,0]-1e-8).sum())
    both=int(np.count_nonzero((z[:,9]>0)&(z[:,10]>0)))
    assert hand==fix==count==0 and both==n and np.max(z[:,13])==0
    rec=dict(evidence=sha(row),code=sha(Path(__file__)),diagnosis=key,registered_trial=False,observed=r['observed'],packets=int(r['packets']),
      station=sha(f),meter=sha(wire),all_wire_records=len(c),last_wire_records=count,pressing=both,steps=n,
      low_stop_N=float(z[:,10].min()),low_thread_N=float(z[:,9].min()),hand_load_steps=hand,flange_steps=fix)
    write(d/'局部撤手.json',rec)
    print(v,tag,key,both,hand,fix,count,rec['low_stop_N'])
if __name__=='__main__':
    assert __debug__
    for v,tag,key in [('V7','A_L05','continuous'),('V8','A_L05','ordered')]:
        check(Path(sys.argv[1]),v,tag,key)
