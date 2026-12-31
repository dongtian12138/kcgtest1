"""Time-step audit of a force spike during an ordinary turn of a rejected
trial. No grade or hold check is produced. A verifier rejection stays
visible, even when simulation of a short prefix is repeatable."""
from pathlib import Path
import sys
import numpy as np
from 封版 import origin
from 比对实参 import report,read,write,sha
from 指令与驱动 import raw,table
from 同握验算 import digest
from 复证峰窗 import library,execute,window
def audit(U,v,t):
    e=U/v/'新策略/联试整程';raw_t=e/'整程'/t;f=raw_t/'finish';m=e/'A/模型'
    store=report/v/'地面';rec=store/'整程'/(t+'.json');z=read(rec)
    assert not z['mechanical_observation'] and not z['passed'] and not z.get('actual_retreat_mm')
    assert z['receipt']['trial_manifest']==sha(raw_t/'manifest.json')
    assert z['grade']==read(raw_t/'result.json')['outcome']and z['grade'].startswith('STOP_')
    if not z['native_ok']:
        refusal=read(store/'核验拒绝'/(t+'.json'))
        assert refusal['receipt']==sha(rec) and not refusal['accepted']
    assert all(sha(m/k)==d for k,d in read(raw_t/'input.json')['source'].items())
    meter=raw_t.with_name(t+'-meter');q=raw(meter/'2.f64',22)
    assert sha(meter/'2.f64')==read(meter/'summary.json')['stages']['finish']['file_sha256']
    sel=[19,13,7];x=q[:,sel];index=int(x.max(1).argmax())
    assert abs(x[index].max()-max(z['forces']['峰N']))<1e-5 and not(q[:,[21,15,9]]>0).any()
    lo=0
    for row in table(f/'trajectory.csv.forces'):
        if int(row['index'])<0:continue
        if lo<=index<lo+int(row['steps']):break
        lo+=int(row['steps'])
    turn=int(row['index']);assert row['act']=='6'
    earlier=[a for a in z['regrasp']if int(a['turn'])<turn]
    assert not any(a['original']=='1'or a['repeat']=='1'or a['release']=='1'for a in earlier)
    assert not any(q['request_support']=='1' or q['reverse_count']!='0' for q in z['qualification']if int(q['turn'])==turn-15)
    assert not any(int(a['index'])<turn for a in z['events'])
    levels=[1,2,4,8,16,32,64];mid=index-lo;first=mid-46;last=mid+47
    assert 0<first<last<int(row['steps'])
    folder=U/'独立诊断'/v/t/'峰值';folder.mkdir(parents=True,exist_ok=True)
    plan=dict(software=sha(Path(__file__)),driver=sha(origin/'复证峰窗.py'),case=t,version=v,source=sha(rec),
        turn=turn,original_grade=z['grade'],native_rc=z['native_rc'],scored=False,idx=index,station=sha(f/f'trajectory.csv.at_{turn}'),
        first=first,end=last,offset=lo,levels=levels)
    if not (folder/'plan.json').exists():
        lib=library(m,folder,[first],False,False);write(folder/'plan.json',dict(plan,binary=sha(lib)))
    else:
        lib=folder/'probe.so';assert dict(plan,binary=sha(lib))==read(folder/'plan.json')
    y=execute(m,raw_t,lib,folder/'nominal',folder,turn,first,last,0)
    assert digest(y)==digest(q[lo:lo+last])
    checked={}
    for name,w in [('guard',78),('sensing',14),('mesh',4),('poses',31)]:
        step=32 if name in ['guard','sensing']else 1
        b=raw(folder/'nominal'/('trace.csv.'+name),w)
        a=raw(f/('trajectory.csv.'+name),w)[lo//step:lo//step+len(b)]
        assert abs(len(b)-((lo+last)//step-lo//step))<=1 and digest(a)==digest(b)
        checked[name]=dict(rows=len(b),sha=digest(a))
    for key in ['lip','event']:
        val=(folder/(('lip'if key=='lip'else'snap')+str(first))).read_bytes()
        if not (folder/key).exists():(folder/key).write_bytes(val)
        assert val==(folder/key).read_bytes()
    rows=[]
    for factor in levels:
        r=execute(m,raw_t,lib,folder/str(factor),folder,turn,first,last,factor)
        assert len(r)==(last-first)*factor and np.max(np.abs(r[factor-1::factor,0]-q[lo+first:lo+last,0]))<1.e-6
        if factor==1:assert digest(r)==digest(q[lo+first:lo+last])
        assert not (r[:,[21,15,9]]>0).any()
        rows.append(dict(factor=factor,hz=7680*factor,raw=digest(r),peak_N=r[:,sel].max(0).tolist(),one_ms_N=window(r[:,sel],factor)))
    write(store/'中止段峰窗'/(t+'.json'),dict(**plan,matched=digest(y),checks=checked,begin_clock=q[lo+first-1,0],
        end_clock=q[lo+last-1,0],physical_steps=last,actions=sha(folder/'actions'),results=rows))
    print(t,turn,last,'steps',[(r['factor'],round(max(r['peak_N']),4))for r in rows])
if __name__=='__main__':assert __debug__;audit(Path(sys.argv[1]).resolve(),*sys.argv[2:4])
