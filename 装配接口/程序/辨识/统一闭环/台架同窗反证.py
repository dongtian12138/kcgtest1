"""Sensitivity check only. Can a smoothed fixture torque distinguish
actual support? Never changes control, the official label or its threshold."""
from 支点 import *
import math

def count(limit):
    rows=[];sources={}
    for version in ['V10','G11']:
        for f in sorted((OUT/'整脉冲反证'/version).glob('A_L*.json')):
            q=OUT/'整脉冲复核'/version/f.name
            repeat=read(q)
            assert repeat['code']==sha(HERE/'旧轨迹测功.py')and repeat['original']==sha(f)
            x=repeat['reproduction']
            assert x==dict(read(f),method=sha(HERE/'单次做功.py'))
            sources[version+'/'+f.name]=sha(q)
            assert x['method']==sha(HERE/'单次做功.py')and x['eligibility_only']
            for r in x['episodes']:
                base=r['noise_Nm']
                required=limit+3.*math.hypot(base,base)
                y=(r['net_work_J']>r['required_J'] and r['preload_capacity_Nm']>=.55
                   and r['middle_Nm']>3.*base and r['measured_Nm']>required)
                if limit==1.028:assert r['proposed']==y
                rows.append((r['supported'],y,dict(version=version,case=f.stem,turn=r['turn'],
                    signal_Nm=r['measured_Nm'],required_Nm=required,open_min_N=r['min_open_stop_N'])))
    assert len(sources)==10
    return dict(inputs=sources,reference_Nm=limit,attempts=len(rows),
        with_load=sum(x for x,y,w in rows),without_load=sum(not x for x,y,w in rows),
        admitted_loaded=sum(x and y for x,y,w in rows),
        admitted_without_load=[w for x,y,w in rows if y and not x])

def audit():
    top=OUT/'台架时窗对照.json';q=read(top)
    assert q['method']==sha(Path(__file__))and q['source']==sha(OUT/'标尺.json')
    old=read(OUT/'标尺.json')
    assert [x['source']for x in q['records']]==old['records']
    assert q['live']==count(old['reference_Nm'])
    assert q['test']==count(math.ceil(max(x['moving_pre_Nm'] for x in q['records'])*1000.)*.001)
    print('unloaded positive screens',len(q['live']['admitted_without_load']),len(q['test']['admitted_without_load']),'out of',q['live']['without_load'],'reference',q['live']['reference_Nm'],q['test']['reference_Nm'])
    return q

def calculate(u):
    import numpy as np
    old=read(OUT/'标尺.json');rows=[]
    for r in old['records']:
        hz=r['hz'];p=u.parents[1]/'整圈数据'/('A_free_'+str(hz)+'.npy')
        x=np.load(p,mmap_mode='r')
        assert hashlib.sha256(x.tobytes()).hexdigest()==r['measurements']
        i=int(np.flatnonzero(x[:,7]>0)[0]);raw=x[:i,5]
        assert i==r['first']and float(raw.max())==r['highest_before_Nm']and hz%20==0
        k=hz//20;c=np.cumsum(np.r_[0.,raw]);avg=(c[k:]-c[:-k])/k
        a=int(avg.argmax())
        rows.append(dict(source=r,moving_pre_Nm=float(avg[a]),start=a,stop_exclusive=a+k,window_steps=k))
    test=math.ceil(max(v['moving_pre_Nm']for v in rows)*1000.)*.001
    write(OUT/'台架时窗对照.json',dict(method=sha(Path(__file__)),source=sha(OUT/'标尺.json'),records=rows,
        live=count(old['reference_Nm']),test=count(test),control_unchanged=True,scored=False,
        scope='Negative control only. Replace the single fixture reference by the largest 50 ms mean at the fixture speed. Re-evaluate the sensor screen on fixed historical motions. Neither optical decisions nor new actions are inferred.'))
    return audit()
if __name__=='__main__':assert __debug__;calculate(Path(sys.argv[1]).resolve())if len(sys.argv)>1 else audit()
