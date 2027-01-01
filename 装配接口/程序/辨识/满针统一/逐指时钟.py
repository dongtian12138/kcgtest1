"""Match a registered trial's force peaks to the last actually available
control packet. Retrospective only, never provide physics to the policy.
"""
from 进度 import *
from 封存 import sample
def extent(mask,i):
    if not mask[i]:return 0
    a=i;b=i+1
    while a and mask[a-1]:a-=1
    while b<len(mask)and mask[b]:b+=1
    return b-a
def measure(v,t):
    p,g,o=paths(v,t);z=read(o/'整程.json');e=read(o/'指力.json')
    assert e['actual_steps']==z['steps'] and z['force_record']==sha(o/'指力.json')
    a=sample(v,t,'监测/2.f64',22);u=sample(v,t,'主试/finish/trajectory.csv.guard',78)
    assert len(a)==e['late_steps']and len(u)==len(a)//32 and (u[:,0]==32*(np.arange(len(u))+1)).all()
    assert np.all(np.diff(a[:,0])>0.)and np.allclose(a[:,1],1/7680,rtol=0.,atol=1.e-11)
    active=lines(p/'finish/trajectory.csv.forces')
    if not active:return
    result=a[:,[19,13,7]]
    # Native finger numbering runs F3, F2, F1. In load_guard.hpp
    # the result, risk and the safety latch use different fields.
    estimated=u[:,[54,53,52]];risk=u[:,[60,59,58]];bands=u[:,[18,17,16]]
    true=np.max(result[:len(u)*32].reshape(-1,32,3),axis=1)
    events=lines(p/'finish/trajectory.csv.events')
    for row in events:
        k=int(row['step'])//32-1
        assert u[k,0]==int(row['step']) and u[k,1]==int(row['index']) and u[k,71]==int(row['event'])
        assert abs(max(risk[k])-float(row['fast_N']))<1.e-8
    rows=[]
    for idx,label in enumerate(('F1','F2','F3')):
        guide=e['all'][idx]['windows']['0']
        source=guide['highest'];f=result[:,idx];i=int(f.argmax())
        if source['stage']==2:
            assert abs(f[i]-guide['N'])<1.e-5
            assert source['stage_step']==i and abs(a[i,0]-source['clock'])<1.e-7,(t,idx,i,source['stage_step'])
        # Packet k is written after integration. Only a packet ending
        # before the selected step could affect it, including exact ties.
        step=i+1;before=i//32-1
        assert u[before,0]<step<=u[before,0]+32
        k=before+1;end=min(len(u),k+24)
        record=next(r for r in active if float(r['t0'])<a[i,0]+1.e-8 and float(r['t1'])>=a[i,0]-1.e-8)
        after=int(risk[k:end,idx].argmax()+k) if k<end else None
        row=dict(finger=label,stage_index_zero=i,solver_step=step,t_s=a[i,0],action=int(record['index']),motion=int(record['act']),
          whole_peak_here=bool(source['stage']==2),physical_N=f[i],duration_ms=extent(f>30.,i)/7.68,
          actual_normal_sum_N=float(a[i,[16,10,4][idx]]),actual_max_point_N=float(a[i,[18,12,6][idx]]),
          last_packet_step=int(u[before,0]),from_packet_ms=(step-u[before,0])/7.68,
          last_result_N=estimated[before,idx],last_risk_N=risk[before,idx],last_slow_bridge_Nm=bands[before,idx],
          held_previous=bool(u[before,73]),guard_previous=bool(u[before,70]),
          next100_max_risk_N=None if after is None else risk[after,idx],
          next100_when_ms=None if after is None else (u[after,0]-step)/7.68,
          around_peak_alarm_events=int((u[max(0,k-24):end,71]>0).sum()),
          cycles_containing_peak_above30=int(np.sum(true[:,idx]>30)),
          cycles_previous_estimate_below30=int(np.sum((true[1:,idx]>30)&(risk[:-1,idx]<30))))
        rows.append(row)
    print(v,t,[(a['action'],round(a['physical_N'],2),round(a['last_risk_N'],2),round(a['duration_ms'],2))for a in rows])
    write(o/'峰值与保护报文.json',dict(v=v,trial=t,registration=sha(o/'登记.json'),record=sha(o/'整程.json'),reader=sha(Path(__file__)),
      measured_steps=len(a),control_packets=len(u),unit='N',part='finish',retrospective=True,results=rows))
if __name__=='__main__':assert __debug__;measure(*sys.argv[1:])
