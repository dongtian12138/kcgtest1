"""Compare the paired thrust settings from exactly one forward checkpoint.
Preserve the no-veto decision history; do not infer a completed assembly."""
import sys,numpy as np,math
from pathlib import Path
from 比对实参 import read,report,sha,write
from 同握验算 import digest,window
from 指令与驱动 import raw,table
def inspect(U,v,t):
    d=U/'独立诊断'/v/t;orig=d/'顺序/记录';w=d/'载荷';z=report/v/'独立起步';x=z/(t+'_负载登记.json');r=read(x);i=r['station']
    assert sha(z/(t+'_时序结果.json'))==r['previous'] and sha(Path(__file__).with_name('起扣负载对照.py'))==r['source']
    assert r['forward_source']==sha(orig/('trace.csv.at_'+str(i)))and r['primary_pose']!=r['forward_source']
    before=read(z/(t+'_时序前缀.json'))['start']
    a=table(orig/'trace.csv.forces');b=sum(int(l['steps'])for l in a if int(l['index'])<i);n=sum(int(l['steps'])for l in a if i<=int(l['index'])<=i+1)
    common={}
    for key,count,k in [('thread.f64',18,1),('2.f64',22,1),('trace.csv.poses',31,1),('trace.csv.mesh',4,1),
                         ('trace.csv.guard',78,32),('trace.csv.sensing',14,32),('pressure.f64',12,1),('bearing.f64',9,1)]:
        base=raw(orig/key,count)[(before+b)//k-before//k:(before+b+n)//k-before//k];q=raw(w/'nominal/记录'/key,count)
        assert len(base)==len(q) and digest(base)==digest(q),key
        common[key]=dict(n=len(q),sha=digest(q))
    arms={}
    for variant in ['nominal','low']:
        s=w/variant/'记录';assert not read(s/'run.json')['warnings'] and not table(s/'trace.csv.regrasp')
        first,coast=table(s/'trace.csv.forces');lock=table(s/'trace.csv.lock')[0]
        y=raw(s/'2.f64',22);g=raw(s/'thread.f64',18);assert len(g)==len(y)and len(g)==int(first['steps'])+int(coast['steps'])
        pressure=y[:,[19,13,7]];z0=float(g[0,16]);z1=float(g[-1,16])
        arms[variant]=dict(thrust=float(lock['thrust_N']),gain=r['differences']['4'][int(variant=='low')],arm=sha(s/'receipt.json'),
           samples=len(g),spin_deg=math.degrees(float(first['spin1'])-float(first['spin0'])),start_mm=z0,post_turn_mm=float(first['depth1']),
           after_pause_mm=z1,net_mm=z1-z0,thread_N=float(g[:,9].max()),guide_N=max(float(first['max_guide']),float(coast['max_guide'])),
           peak_N=pressure.max(0).tolist(),ms100_N=window(pressure),alarms=table(s/'trace.csv.events'),trace=sha(s/'2.f64'))
    assert [arms[k]['thrust']for k in ['nominal','low']]==r['differences']['3']
    print('identical',n,'steps',len(common),'streams')
    for k,s in arms.items():print(k,s['thrust'],s['gain'],s['spin_deg'],s['post_turn_mm'],s['after_pause_mm'],max(s['peak_N']),s['thread_N'],s['alarms'])
    write(z/(t+'_负载对照.json'),dict(analysis=sha(Path(__file__)),registered=sha(x),shared=common,arms=arms,scored=False,whole_run=False))
if __name__=='__main__':assert __debug__;inspect(Path(sys.argv[1]),*sys.argv[2:4])
