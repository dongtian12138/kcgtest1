"""Keep per-grasp outcomes, response timing, load and rejection side by
side. A short segment is never a completed assembly, even with a clean
three-second terminal hold. All command and scoring checks are separate."""
from 支点 import *
from 指令与驱动 import raw
from 回读测功 import observe
from 同握验算 import window
import numpy as np
def assess(U,name,label):
    d=U/'统一闭环/实验'/name/label/'记录';meta=OUT/'短段'/name/(label+'.json')
    doc=read(meta);stamp=doc['stamp'];key=stamp['tag'];old=U/'统一闭环/来源'/key
    assert not stamp['from_tray']and not stamp['score']and stamp['source']==sha(old/'manifest.json')
    assert doc['receipt']==sha(d/'receipt.json')and doc['record']==sha(d/'run.json')
    assert all(sha(d/k)==info['sha']for k,info in doc['streams'].items())
    h=read(d/'receipt.json')
    log=table(d/'trace.csv.forces');source=table(old/'finish/trajectory.csv.forces')
    assert h['source']==sha(old/'manifest.json')and h['station']==stamp['at']and h['build']==stamp['sources']
    turn=stamp['at'];q=doc['signals'];begin=sum(int(row['steps'])for row in source if 0<=int(row['index'])<turn)
    y=raw(d/'2.f64',22);z=raw(d/'thread.f64',18);first=float(log[0]['t0'])
    assert np.array_equal(y[:,0],raw(d/'pressure.f64',12)[:,0])
    assert not np.any(z[:,13]!=0.)
    assert abs(y[0,0]-first-1./7680)<1.e-7 and abs(y[-1,0]-float(log[-1]['t1']))<1.e-7
    assert not read(d/'run.json')['warnings']
    settled=None
    permits=[b for b in q['regrasp']if b['release']=='1'];assert len(permits)<=1
    if permits:
        assert q['regrasp'][-1]==permits[0]
        assert all(permits[0][k]=='1'for k in ('views','work','balanced','valid'))
    L=log[-1];depart=d/'trace.csv.departure'
    if L['index']=='-1':
        de=table(depart)[0]
        assert L['steps']=='23040' and permits
        piece=y[-23040:];b=z[-23040:]
        clear=np.max(piece[:,[4,10,16,9,15,21]],axis=1)==0
        assert abs(b[:,10].min()-float(L['min_stop']))<1.e-7
        assert abs(b[:,9].min()-float(L['min_thread']))<1.e-7
        settled=dict(readback=de,loaded=bool(np.all(b[:,10]>0)and np.all(b[:,9]>0)),low_stop_N=float(b[:,10].min()),
                     low_thread_N=float(b[:,9].min()),max_seal_N=float(b[:,14].max()),free=int(clear.sum()),all=23040,
                     simultaneous=int(((b[:,9]>0)&(b[:,10]>0)&clear).sum()))
    shots=[]
    c=d/'camera/optics.jsonl'
    if c.exists():
        for line in c.read_text().splitlines():
            r=json.loads(line);i=r['read'];op=next(k for k in log if int(k['index'])==i)
            assert abs(float(op['t1'])-float(r['clock'])-.5)<1.e-7
            assert any(x['open']==str(i)and int(x['views'])==int(r['compatible']) for x in q['regrasp'])
            shots.append(dict(open=i,expected=sha(d/'camera'/f'exposure_{i}.npz'),compatible=r['compatible'],
                              clear=r['clear'],views=r['evidence']['readings']))
    assert len(shots)==sum(x['views']!='-2'for x in q['regrasp'])
    sight=d/'camera/view_plan.jsonl';aim=list(map(json.loads,sight.read_text().splitlines()))if sight.exists()else []
    counter=[];origin=raw(old/'2.f64',22);i0=begin
    for stage in source:
        j=int(stage['index'])
        if j<turn or j<0:continue
        if j>stamp['last']:break
        n=int(stage['steps'])
        if n and stage['act']in ['6','5']:
            f=origin[i0:i0+n,[19,13,7]]
            counter.append(dict(j=j,measured_peak=f.max(0).tolist(),mean100=window(f) if n>=768 else None,delta_mm=float(stage['depth1'])-float(stage['depth0']),
              last=float(stage['depth1']),peak_stop_N=float(stage['max_stop'])))
        i0+=n
    signals=None
    if q['qualification']and 'approach_peak_Nm'in q['qualification'][0]:signals=observe(d,d/'receipt.json')
    observed=bool(settled and settled['readback']['observed']=='CLEAR'and settled['simultaneous']==23040 and settled['max_seal_N']>0 and not doc['fixed_steps']and not doc['wire_bytes'])
    obj=dict(script=sha(Path(__file__)),version=name,source=sha(meta),station=stamp['station'],motion_digest=stamp['proposal'],score=False,tag=key,
           outcome=doc['stop'],sole_permit=permits[0]['open']if permits else None,hold=settled,terminal_observed=observed,frames=shots,view_selection=aim,
           triggers=q['events'],max_N=doc['peak_N'],mean100_N=doc['peak100_N'],guarded=bool(q['events']),program=h['lib'],prior=counter,probes=signals,
           horizon_s=doc['seconds'],steps=doc['n'],pressure_motion=sha(d/'pressure.f64'),phase_log=sha(d/'trace.csv.forces'),
           first_t=first,last_t=float(y[-1,0]),first_depth=float(log[0]['depth0']),last_depth=doc['end_mm'],final_stop_N=doc['end_load_N'])
    write(OUT/'短段核对'/name/(label+'.json'),obj)
    print(name,label,doc['n'],'crest',round(max(obj['max_N']),2),'window',round(max(obj['mean100_N']),2),'load',round(doc['end_load_N'],3),
       'guard',obj['guarded'],'permission',obj['sole_permit'],'clear+hold',observed,flush=True)
def main():
    for name in sys.argv[2:]:
        for f in sorted((OUT/'短段'/name).glob('*.json')):
            if name in ('aba','monotone','power','uniform'):continue
            assess(Path(sys.argv[1]),name,f.stem)
if __name__=='__main__':assert __debug__;main()
