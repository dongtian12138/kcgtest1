"""Bind the full control branch to the previous TE exposure and force
history. The extra grip is never scored as a completed assembly."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
here=Path(__file__).resolve().parent
from 槽边传力 import data,sha,read,table
from 整段复核 import latch
def verify(e,out):
    f=out/'对槽';s=e/'对槽同姿';trial=s/'follow/TE_L09';base=s/'carry/TE_L09'
    doc=read(f/'再握登记.json');assert doc['before']==sha(base/'receipt.json')and doc['implementation']==sha(here/'可见间隙再握.py')
    assert sha(trial.parent/'build.json')==doc['build'] and doc['scored']==False
    m=read(trial.parent/'build.json');a=read(base.parent/'build.json')
    diff=[k for k,v in a['source'].items()if v!=m['source'][k]]
    assert set(diff)=={'finish/光学接口.py','finish/continuous.cpp'}
    assert all(sha(trial.parent/'模型'/k)==h for k,h in m['source'].items())
    pre=table(base/'trace.csv.forces');post=table(trial/'trace.csv.forces')
    assert [i['index']for i in pre]==[str(j)for j in range(223,229)]
    assert pre==post[:len(pre)]
    common=sum(int(i['steps'])for i in pre);signals={}
    for k,w in [('2.f64',22),('trace.csv.poses',31),('trace.csv.guard',78),('trace.csv.sensing',14),
                ('trace.csv.mesh',4),('thread.f64',18),('pressure.f64',12),('bearing.f64',9)]:
        x,y=data(base/k,w),data(trial/k,w)
        assert x.tobytes()==y[:len(x)].tobytes()
        if w not in [78,14]:assert len(x)==common
        signals[k]=dict(prefix=sha(base/k),new=sha(trial/k),matched=len(x))
    with np.load(base/'camera/exposure_228.npz')as a,np.load(trial/'camera/exposure_228.npz')as b:
        assert len(a.files)==len(b.files)==6 and all(a[k].tobytes()==b[k].tobytes()for k in a.files)
    seq=lambda p:[json.loads(line)for line in p.read_text().splitlines()if line.strip()]
    photo=seq(trial/'camera/open_angle.jsonl');obs=seq(trial/'camera/optics.jsonl')
    assert photo[0]['confirmed'] and photo[0]['code']>0 and photo[0]['clock']==obs[0]['clock']
    assert obs[0]['evidence']==read(base/'camera/optics.jsonl')['evidence']
    approve=table(trial/'trace.csv.regrasp')
    assert approve[0]==table(base/'trace.csv.regrasp')[0]
    assert not any(int(s['release'])for s in approve)
    align=table(trial/'trace.csv.reindex')
    assert len(align)==1 and int(align[0]['code'])==photo[0]['code']
    u=align[0];assert float(u['shift'])+float(u['chosen'])<=28.+1.e-8 and float(u['proof'])==5.5
    assert float(u['chosen'])>=float(u['proof'])+3.75
    assert int(u['open'])==photo[0]['read']==228
    run=read(trial/'run.json');assert not run['warnings']
    endpoint=bool(int(post[-1]['index'])>=243)
    ks=[r for r in post if int(r['index'])>228]
    intervals={}
    for step in [229,236,238,240]:
        if any(int(k['index'])==step for k in ks):intervals[step]=latch(trial,step)
    feed=float(post[-1]['depth1'])-float(pre[-1]['depth1'])
    result=dict(code=sha(Path(__file__)),latch=sha(here/'整段复核.py'),inputs=sha(f/'再握登记.json'),asset=sha(trial/'receipt.json'),
        clock_start=photo[0]['clock'],registration=align,common_steps=common,streams=signals,result=run['decision'],
        trigger=photo,views=[r['evidence']for r in obs],permissions=approve,changed=diff,completed_interval=endpoint,
        added_depth_mm=feed,initial_mm=float(pre[-1]['depth1']),final_mm=float(post[-1]['depth1']),actions=intervals,
        alarm=table(trial/'trace.csv.events'),control_sha=sha(trial/'trace.csv.forces'),scored=False)
    (f/'再握对照.json').write_text(json.dumps(result,ensure_ascii=False,indent=1,allow_nan=False,default=lambda x:x.item())+'\n')
    print(common,endpoint,round(feed,6),result['alarm'],result['final_mm'])
    for k,v in intervals.items():print(k,v['peak_finger_F123_N'],v['flange_steps'],v['peak_stop_N'])
if __name__=='__main__':assert __debug__;verify(Path(sys.argv[1]),Path(sys.argv[2]))
