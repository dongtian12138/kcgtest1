"""Align geometry to the original actuator clock. A sparse anchor can be
earlier than a dense witness. Compare the entire pre-trigger approach and
the actual first packets, never infer timing from a planned ramp alone."""
from 进度 import *
from 封存 import reference_rows,sample
from 法兰间距 import load,distance,mj
def audit(v,t,turn):
    p,g,o=paths(v,t);f=p/'finish'
    config=spec(v);m=cmodel(v)
    manifest=read(p/'manifest.json')
    assert sha(p/'manifest.json')==read(o/'原生复核.json')['manifest']
    for k in ('trajectory.csv.forces','trajectory.csv.transfer_state','trajectory.csv.qualification'):
        assert sha(f/k)==manifest['finish/'+k]
    z=read(o/'整程.json')
    phases=lines(f/'trajectory.csv.forces')
    mark,=[r for r in lines(f/'trajectory.csv.transfer_state') if int(r['index'])==turn+3]
    action,=[r for r in phases if int(r['index'])==turn+2 and r['act']=='5']
    q,=[r for r in lines(f/'trajectory.csv.qualification') if int(r['turn'])==turn]
    start=sum(int(r['steps'])for r in phases if 0<=int(r['index'])<turn+2)
    end=start+int(action['steps']);trigger=int(mark['hit']);assert start<trigger<end==int(mark['step'])
    clock=float(action['t0'])+(trigger-start-1)/7680.
    pose=reference_rows(v,t,f/'trajectory.csv.poses',31,start-1,end)
    assert abs(pose[trigger-start-1,0]-clock)<1e-7
    physical=mj.MjModel.from_binary_path(str(p/'start/live.mjb'));data=mj.MjData(physical);load(physical,data,p)
    X,calls,parts=distance(physical,data,pose[:,1:]);A=X[:,:,0];i,h=map(int,np.unravel_index(np.argmin(A),A.shape))
    earliest=int(trigger-start-1)
    assert abs(pose[0,0]-float(action['t0']))<1e-7
    plate=raw(p/'digits.f32.fixture',36,4)
    guard=sample(v,t,'主试/finish/trajectory.csv.guard',78)
    assert hashlib.sha256(memoryview(guard)).hexdigest()==manifest['finish/trajectory.csv.guard']
    k=int(np.searchsorted(guard[:,0],trigger));assert guard[k,0]==trigger and guard[k,1]==turn+2
    below=np.flatnonzero(A[:,h]<.32)
    rows=guard[(guard[:,0]>=trigger)&(guard[:,1]==turn+2)]
    assert np.all(np.diff(rows[:,0])==32)
    ref=float(q['required_Nm']);moment=float(q['approach_peak_Nm'])
    sm=(ref-1.676)/(3.*math.sqrt(2))
    nominal=(1.12*float(q['reference_Nm'])/(.003*23.6*np.clip((moment-3.*sm)/(.003*23.6*19.6),.45,1.)))if moment>ref else 0.
    qstep=read(p/'start/start.json')['case']['quant']
    assert qstep==.1 and mark['evidence']=='1'
    lift=np.maximum(0.,rows[:,27]-np.clip(np.minimum.accumulate(rows[:,27]),rows[0,27]-qstep,rows[0,27])-qstep)
    tick=math.pi/1440.
    original=np.minimum(3.*tick,lift/78.03) if nominal>0 else np.full(len(lift),3.*tick)
    proposed=np.minimum(3.*tick,np.maximum(0.,lift-.35)/78.03)
    delta_ids=np.flatnonzero(original!=proposed)
    eligible=int(delta_ids[0])*32 if len(delta_ids)else None
    before=guard[(guard[:,1]==turn+2)&(guard[:,0]<trigger)]
    # Read the unmodified command trace. The initial safe aperture is zero
    # until the drain starts, so the ordinary half-open floor is binding.
    # Between deliveries the quantized axial reading is held constant.
    # Include the packet at or before the end of braking.
    assert 'move_s=2.25,duration=move_s+.25' in (m/'finish/transmission.hpp').read_text()
    off=2.5+.1*int(q['settle_blocks'])
    ref_packet=int(np.flatnonzero(before[:,3]<=off)[-1])
    approach=before[ref_packet:,27]-before[ref_packet,27]
    first32=float(pose[int(below[0]),0]-pose[0,0])if len(below)else None
    extra=dict(begin_s=off,measured_origin_mm=float(before[ref_packet,27]),
        upper_excursion_mm=float(max(approach)),lower_excursion_mm=float(min(approach)),
        upper_cap_active_packets=int((approach>.5).sum()),
        first_below_032_age_s=first32,initial_gate_mm=.5,suggested_gate_mm=.9,
        max_eligible_ticks=float(max(proposed)/tick),original_eligible_ticks=float(max(original)/tick),
        first_post_trigger_packet_ms=(rows[1,0]-rows[0,0])/7.68)
    fixture=read(p/'clearance.json')['fixture']
    linked={k:round(1000.*(e['t']-clock),6)for k,e in fixture.items() if k.startswith('finger_')and e['t']>=float(action['t0'])and e['t']<=float(action['t1'])}
    witness=dict(v=v,t=t,turn=turn,j=turn+2,scored=False,source=sha(Path(__file__)),native=z['original'],
        trial=sha(o/'整程.json'),registered_control=config['root'],fixture=sha(p/'clearance.json'),
        pose_origin=manifest['finish/trajectory.csv.poses'],clock_origin=manifest['finish/trajectory.csv.transfer_state'],
        time_model='controller reads pre-step pose at hit, next received packet 32 physical steps later',
        trigger=trigger,trigger_s=clock,measured_min_s=float(pose[i,0]),
        min_after_steps=i-earliest,min_after_ms=(i-earliest)/7.68,
        closest_body_group=h,minimum_mm=float(A[i,h]),pre_trigger_low_mm=float(A[:earliest,h].min()),
        at_trigger_mm=float(A[earliest,h]),first_under_032_ms=float(below[0]-earliest)/7.68 if len(below)else None,
        anchor_relative_ms=linked,encoder_quantum_mm=qstep,initial_radial_N=float(nominal),
        held_n=bool(nominal>0),quantized_wrist_z=rows[:5,27].tolist(),
        delta_test_mm=.35,first_eligible_step_after_hit=eligible,
        first_eligible_ms=None if eligible is None else eligible/7.68,actual_lift_mm=lift.max(),
        delayed_opening_reaches_min_in_time=eligible is not None and i>=earliest+eligible,
        pre_release=extra,prior_packets=len(before),samples=len(A),cad_tests=calls,parts=parts,flange_events=len(plate))
    write(o/f'开指时序-{turn+2}.json',witness)
    for key in ('trigger_s','measured_min_s','min_after_ms','minimum_mm','pre_trigger_low_mm','at_trigger_mm','first_under_032_ms','anchor_relative_ms','initial_radial_N','first_eligible_ms','actual_lift_mm'):
        print(key,witness[key])
if __name__=='__main__':assert __debug__;audit(sys.argv[1],sys.argv[2],int(sys.argv[3]))
