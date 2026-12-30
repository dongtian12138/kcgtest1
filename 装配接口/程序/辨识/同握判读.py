"""Compare two completed auxiliary trials of the same grip. The change
is in axial command only. It is not a cross-grip repeat vote."""
from pathlib import Path
import csv,hashlib,sys,os,math,json,numpy as np
from 整程 import sha,read
from 螺套回矩 import cols,mm
def first(path):
    with path.open()as f:
        y=list(csv.DictReader(f))
        assert len(y)==1
        return y[0]
def inspect(w,d):
    key=w.name;a=w/'unchanged';b=w/'relief';index=read(a/'audit.json');alt=read(b/'audit.json')
    assert index['mode']=='unchanged' and alt['mode']=='relief'
    for field in ('input','source','controller','observer','station','plant','code','step0','probe0','result','turn'):assert index[field]==alt[field]
    assert sha(Path(__file__).with_name('同握对照.py'))==index['code']
    assert sha(w/'plant.hpp')==index['plant']and sha(w/'observe.cpp')==index['observer']
    receipt=read(d/'整程'/(key+'.json'));assert receipt['receipt']['trial_result']==index['result']
    assert receipt['receipt']['current_input']==index['input'] and receipt['model']==index['source']
    assert index['status']==alt['status']==0 and not index['rescored']and not alt['rescored']
    head=index['step0'];on=index['probe0'];cut=on+11520
    origin=read(d/'回矩窗口'/(key+'.json'))
    assert origin['result']==index['result'] and origin['authority']>0
    checked={}
    for label,stream in index['streams'].items():
        file=label if label.endswith('.f64')else'trace.csv.'+label
        assert stream['source']==alt['streams'][label]['source']
        assert stream['actual']==sha(a/file)and alt['streams'][label]['actual']==sha(b/file)
        v=mm(a/file,stream['columns']);u=mm(b/file,stream['columns'])
        stride=32 if label in ('guard','sensing')else 1
        n=cut//stride-head//stride
        assert index['through']//stride-head//stride==len(v)==stream['shared_rows']
        assert v[:n].tobytes()==u[:n].tobytes()
        k=min(len(u),len(v));ids=np.flatnonzero(np.any(v[:k]!=u[:k],axis=1))
        checked[label]=dict(original_rows=len(v),arm_B_rows=len(u),common_prefix=n,first_change=int(ids[0])if len(ids)else None,
              original_sha=stream['source'],A=stream['actual'],B=alt['streams'][label]['actual'],cols=stream['columns'])
    details=[];profiles=[]
    for path,rec in [(a,index),(b,alt)]:
        reserve=first(path/'trace.csv.reserve');ready=first(path/'trace.csv.preload')
        q0=first(path/'trace.csv.qualification');assert q0==rec['vote']
        qtime=600+24*int(q0['settle_blocks'])
        assert int(q0['turn'])==index['turn']==int(reserve['turn'])and int(q0['pressure_test'])==0
        assert int(reserve['valid'])==1
        sense=mm(path/'trace.csv.sensing',14);g=mm(path/'trace.csv.guard',78)
        assert np.array_equal(g[:,:2],sense[:,:2])
        gp=g[g[:,1]==int(reserve['index'])]
        v=sense[sense[:,1]==int(reserve['index'])][:qtime]
        assert np.all(np.diff(v[:,0])==32)
        first_zero=read(d/'制动对照/静稳窗.json')['replayed']
        zero=next(v for v in first_zero if v['case']==key and v['turn']==index['turn'])['force_offset']
        packets=v[:,[2,3,5]].copy()
        packets[:,:2]-=np.array(zero)
        # Inputs to both programs are identical until just after the
        # 360th packet. Reads in the two decision windows can then differ.
        exercise=float(-np.diff(packets[:,2])@(.5*(packets[1:,1]+packets[:-1,1]))*math.pi/180)
        assert abs(exercise-float(reserve['net_work_J']))<2.e-9
        for j in range(600,qtime+1,24):
            F,T,roll=packets[j-24:j].mean(0)
            work=float(-np.diff(packets[:j,2])@(.5*(packets[1:j,1]+packets[:j-1,1]))*math.pi/180)
            profiles.append(dict(mode=rec['mode'],last_packet=j,mean_axial_N=F,mean_moment_Nm=T,
                displacement_deg=packets[0,2]-roll,work_J=work,lever_mm=-1000.*T/F))
        assert abs(F-float(reserve['braked_N']))<1.e-7 and abs(T-float(reserve['braked_Nm']))<1.e-8
        t=mm(path/'thread.f64',18);spin=mm(path/'spin.f64',len(cols));a0=on-head
        assert sha(path/'spin.f64')==rec['spin']
        assert len(t)==int(q0['step'])-head and np.all(np.isfinite(t))
        assert np.max(abs(spin[:,3:11].sum(1)-spin[:,11]-spin[:,14]))<1.e-8
        i0=int(gp[0,0])-on-1;i1=int(gp[qtime-1,0])-on-1
        assert 0<=i0<i1<len(spin)
        part=spin[i0:i1+1]
        force=t[a0+i0:a0+i1+1]
        live_angle=np.diff(part[:,1])
        fwork=part[:-1,3]@live_angle
        # Work along the relative spin coordinate. No power balance with
        # wrist work is asserted. Include all six-axis and elastic channels
        # before interpreting the difference as dissipation.
        final=(gp[qtime-24:qtime,0].astype(int)-on-1)
        brake=spin[final[0]:final[-1]+1]
        leg=spin[:,3:11].sum(1)-spin[:,11]
        details.append(dict(mode=rec['mode'],approved=q0['current']=='1',common_valid=q0['condition']=='1',lever_pass=ready['positive']=='1',
            strict_work=q0['above_work']=='1',formal_support_retest=q0['pressure_test']=='1',
            measured_axial_N=F,nominal_target_N=float(reserve['force_target_N']),measured_torque_Nm=T,
            arm_deg=float(reserve['arm_roll_deg']),wrist_work_J=exercise,lever_mm=-1000.*T/F,
            spin_change_deg=np.degrees(part[-1,1]-part[0,1]),spin_range_deg=np.degrees(np.ptp(part[:,1])),
            body_feed_mm=force[-1,16]-force[0,16],relative_finger_work_J=fwork,
            decision_integration_step=int(q0['step']),frames=len(t),stop_max_N=t[:,10].max(),end_depth_mm=t[-1,16],
            pulse_packets=qtime,brake_steps=len(brake),alarms=int(np.sum(g[:,71]>0)),
            brake_terms_Nm=dict(zip(cols[3:12],brake[:,3:12].mean(0))),max_net_error_Nm=abs(leg).max()))
    sf=next(x['sigma_N'] for x in read(d/'许可路径'/(key+'.json'))['windows']if x['approved'])
    change=details[0]['measured_axial_N']-details[1]['measured_axial_N']
    sync=[q for q in profiles if q['last_packet']==600]
    assert len(sync)==2
    diff=sync[0]['mean_axial_N']-sync[1]['mean_axial_N']
    dm=sync[1]['mean_moment_Nm']-sync[0]['mean_moment_Nm']
    output=d/'同握支承';output.mkdir(parents=True,exist_ok=True)
    c=output/(key+'.csv')
    with c.open('w',encoding='utf-8-sig',newline='')as h:
        doc=csv.DictWriter(h,list(profiles[0]),lineterminator='\n');doc.writeheader();doc.writerows(profiles)
    report=dict(name=key,origin=index['result'],model=index['source'],control=index['controller'],station=index['station'],
      source=sha(Path(__file__)),cpp=sha(w/'observe.cpp'),plant=sha(w/'plant.hpp'),binary=sha(w/'probe.so'),
      tapping=sha(Path(__file__).with_name('螺套回矩.hpp')),launch=index['code'],controller_branch='single-grasp command relief only',
      baseline=sha(a/'audit.json'),altered=sha(b/'audit.json'),decision_action=index['turn']+5,shared_control_step=360,
      common_before_change=cut-head,turn=index['turn'],source_streams=checked,brake_sha=sha(c),windows=details,
      final_windows_change_N=change,common_600_change_N=diff,common_600_moment_B_minus_A_Nm=dm,
      elapsed_between_final_windows_s=abs(details[0]['pulse_packets']-details[1]['pulse_packets'])/240.,
      comparison_scale_N=3*math.sqrt(2.)*sf,large_vs_scale=bool(diff>3*math.sqrt(2.)*sf),
      scope='Segment ends at the opening vote. Not a withdrawal, hold, or second-grip pressure test.',rescored=False)
    (output/(key+'.json')).write_text(json.dumps(report,allow_nan=False,ensure_ascii=False,indent=1,default=lambda v:v.item())+'\n')
    print(key,report['common_before_change'],change,[(m['approved'],m['stop_max_N'],m['spin_change_deg'],m['end_depth_mm'])for m in details])
if __name__=='__main__':
    if not __debug__:raise SystemExit('requires checks')
    inspect(Path(sys.argv[1]),Path(sys.argv[2]))
