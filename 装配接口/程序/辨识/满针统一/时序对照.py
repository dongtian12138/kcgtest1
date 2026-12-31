"""Results of transient and late-arm-queue diagnostics, separately
denominated from the initial conditions and from full system trials."""
from 进度 import *
from 受力全窗 import worst
def one(v,mode,duration):
    case='后段延迟'if duration else'临界后段'
    name=f'{case}/{mode}/begin_71040_lag_{duration}'
    directory=D/'P52'/name;d=directory/'记录'
    note=O/'P54'/(name+'.json');q=read(note);meta=read(directory/'登记.json')
    assert not q['scored']and q['local_only_verified']and not q['alarms']
    assert q.get('stage',q.get('trial'))==sha(directory/'登记.json')
    app=meta['controller']['program'];registered=read(O/v/'定版.json')
    assert meta['lag']==duration and app['mode']==registered['mode']==mode
    assert (app['program'],app['regulator'])==(registered['assembly']['finish/continuous.cpp'],registered['assembly']['control/load_guard.hpp'])
    for k,x in q.get('streams',q.get('identical')).items():
        assert x.get('digest',x.get('hash'))==sha(d/k)
    a=raw(d/'2.f64',22);h=raw(d/'thread.f64',18);w=raw(d/'trace.csv.guard',78)
    assert len(h)==len(a)and len(h)>23040
    r=lines(d/'trace.csv.forces')
    def step(i):return sum(int(b['steps'])for b in r if 0<=int(b['index'])<i)
    assert step(999)==len(h)
    start=step(198)
    assert (h[start:,9:11]>0.).all()and (h[start:,13]==128.).all()and (h[start:,14]>0).all()
    assert not a[start:,[4,10,16,9,15,21]].any()and not a[:,[9,15,21]].any()
    assert (d/'cable_hand.f64').stat().st_size==0
    witness=lines(d/'trace.csv.departure')[-1]
    assert witness['observed']=='CLEAR'and int(witness['packets'])==720
    proof=q['proof'][-1];readback=lines(d/'trace.csv.regrasp')[-1]
    assert all(int(readback[x])for x in ['release','valid','balanced','work','views'])
    assert int(proof['challenge_n'])==600
    assert float(proof['actual_work_J'])>float(proof['required_J'])and float(proof['balanced_capacity'])>=.55
    force=a[:,[19,13,7]];mask=np.any(force>30.,axis=1)
    values=force.max(0);assert np.max(abs(values-q['peaks']))<1.e-12
    hold=w[(w[:,1]==194)]
    excess=np.flatnonzero(np.diff(np.r_[0,hold[:,58:61].max(1)>30.,0]))
    ident=read(O/'P54/旋入时序'/mode/f'begin_71040_lag_{duration}.json')
    assert ident['steps']==step(194)+768
    for k,width,period in [('2.f64',22,1),('thread.f64',18,1),('trace.csv.poses',31,1),('trace.csv.mesh',4,1),('trace.csv.sensing',14,32),('trace.csv.guard',78,32)]:
        chunk=raw(d/k,width)[:ident['steps']//period]
        assert hashlib.sha256(chunk.tobytes()).hexdigest()==ident['streams'][k]
    return dict(name=name,comparable=sha(note),command_delay=duration,delay_ms=duration/7.68,actual_steps=len(a),pin_min=int(h[:,13].min()),
        turn_peak_N=force[:step(194)].max(0).tolist(),test_peak_N=force[step(195):step(196)].max(0).tolist(),all_peak_N=values.tolist(),
        mean100_peak_N=[worst(x,100)[0]for x in force.T],above30_ms=np.count_nonzero(mask)/7.68,
        longest_hold_alert_packets=int(np.diff(excess.reshape(-1,2),axis=1).max(initial=0)),
        final_depth_mm=h[-1,16],stop_min3_N=h[-23040:,10].min(),thread_min3_N=h[-23040:,9].min(),clear=witness,
        work_J=float(proof['actual_work_J']),need_J=float(proof['required_J']),capacity_Nm=float(proof['balanced_capacity']),
        main_peak_Nm=float(proof['approach_peak_Nm']),required_Nm=float(proof['required_Nm']),earliest_at_s=float(r[0]['t0']),
        final_seat_N=h[-1,10],control=app['program'],regulator=app['regulator'])
def run(v,mode):
    entries=[one(v,mode,d)for d in [0,32,64]]
    assert len({e['control']for e in entries})==1 and len({e['regulator']for e in entries})==1
    assert len({e['earliest_at_s']for e in entries})==1
    for r in entries:
        print(round(r['delay_ms'],3),np.round(r['all_peak_N'],2),round(r['stop_min3_N'],2),round(r['work_J']-r['need_J'],6))
    write(O/v/'触肩至撤手时序对照.json',dict(variant=v,mode=mode,source=sha(Path(__file__)),local_only=True,from_tray=False,graded=False,
        motion_hz=7680,examples=entries,window='loaded ground grasp, t=9.25 s to withdrawal and 3 s hold',
        perturbation='extra wrist command delivery delay from the late stroke through release. Not device telemetry.'))
if __name__=='__main__':assert __debug__;run(*sys.argv[1:])
