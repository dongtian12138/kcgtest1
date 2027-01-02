"""Associate every real guard trip or reset with the sensor packet and
physical reaction, using a closed record only. No control or score here."""
from 进度 import *
from 封存 import sample
def report(v,t):
    p,g,o=paths(v,t);rec=read(o/'整程.json')
    assert rec['trial']==t and rec['registered']==sha(o/'登记.json') and rec['record']==sha(p/'result.json')
    assert rec['controller']==spec(v)['assembly']['finish/continuous.cpp']
    force=sample(v,t,'监测/2.f64',22)
    q=sample(v,t,'主试/finish/trajectory.csv.guard',78)
    h=sample(v,t,'主试/finish/m2_steps.f64',18)
    manifest=read(p/'manifest.json')
    for k in ('forces','events','regrasp'):
        key='finish/trajectory.csv.'+k
        assert sha(p/key)==manifest[key]
    assert rec['steps_7680']==len(h)==len(force)and len(q)==len(h)//32
    assert np.array_equal(q[:,0],32*np.arange(1,len(q)+1))
    assert hashlib.sha256(memoryview(force)).hexdigest()==read(o/'指力口径.json')['channels']['finish']['digest']
    assert hashlib.sha256(memoryview(q)).hexdigest()==manifest['finish/trajectory.csv.guard']
    assert hashlib.sha256(memoryview(h)).hexdigest()==manifest['finish/m2_steps.f64']
    ledger=lines(p/'finish/trajectory.csv.events')
    assert len(ledger)==np.count_nonzero(q[:,71]) and sum(int(a['event'])>0 for a in ledger)==rec['alarms']
    approvals=lines(p/'finish/trajectory.csv.regrasp')
    outcomes=[]
    hz=7680
    for e in ledger:
        step=int(e['step']);n=step//32-1;event=int(e['event']);j=int(e['index']);i=step-1
        assert q[n,0]==step and q[n,1]==j and q[n,71]==event
        assert abs(float(e['fast_N'])-q[n,58:61].max())<1.e-8
        if event<0:continue
        # The command logged at this step can affect only subsequent steps.
        a=max(step-hz//10,0);b=min(step+hz//10,len(h))
        before=force[a:step,[19,13,7]]
        peak,k=np.unravel_index(before.argmax(),before.shape);i0=a+int(peak)
        top=step//32;path=q[max(0,top-4):top]
        readings=path[:,[60,59,58]]
        if event==2:assert len(path)==4 and np.all(readings.max(1)>30.)
        actions=[int(c[1])for c in q[n+1:]if c[71]<0]
        again=[int(x['turn'])for x in approvals if int(x['turn'])>j and int(x['release'])]
        ups=force[step:b,[19,13,7]] if b>step else None
        remaining=np.nonzero((ups==0).all(1))[0] if ups is not None else []
        outcomes.append(dict(j=j,event=event,step=step,time_s=float(force[i,0]),finger='F'+str(k+1),
            peak_prior_100_N=float(before[peak,k]),peak_prior_step=i0+1,peak_to_trip_ms=(i-i0)/7.68,
            risk_N=readings.tolist(),at_trip_N=force[i,[19,13,7]].tolist(),
            prior_100_mean_N=before.mean(0).tolist(),contact_tooth_N=float(h[i,9]),stop_N=float(h[i,10]),
            stop_before_min_N=float(h[a:step,10].min()),stop_before_max_N=float(h[a:step,10].max()),pairs=int(h[i,13]),
            body_depth_mm=float(h[i,16]),torque_Nm=float(force[i,[20,14,8]].sum()*.001),
            max_next100_N=None if ups is None else float(ups.max()),
            next_zero_ms=None if not len(remaining) else (int(remaining[0])+1)/7.68,
            next_reset=actions[0]if actions else None,next_positive_release=again[0]if again else None))
    write(o/'保护事件时序.json',dict(v=v,t=t,score_change=False,source=sha(o/'整程.json'),reader=sha(Path(__file__)),
            stream=manifest['finish/trajectory.csv.guard'],order=['F1','F2','F3'],events=outcomes))
    print(v,t,len(outcomes),[(z['j'],round(z['peak_prior_100_N'],3),round(z['peak_to_trip_ms'],2),round(z['stop_N'],2),z['next_positive_release'])for z in outcomes])
if __name__=='__main__':assert __debug__;report(*sys.argv[1:])
