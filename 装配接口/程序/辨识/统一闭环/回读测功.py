"""Audit the proposed controller condition on existing raw measurements.
Every old reception is kept even where one would have stopped earlier.
These comparisons are diagnostics, not revised trials or new observations."""
from 支点 import *
from 指令与驱动 import raw
import numpy as np, math
def inputs(q,m0):
    y=q[:,3]-m0
    area=np.cumsum(np.r_[0.,y])
    peak=float(np.max((area[12:]-area[:-12])/12.))
    return y,peak
def observe(folder,log,kind='trace.csv'):
    lock=table(folder/(kind+'.lock'));reserve=table(folder/(kind+'.reserve'));groups=table(folder/(kind+'.forces'))
    s=raw(folder/(kind+'.sensing'),14);q=raw(folder/(kind+'.guard'),78)
    closures=table(folder/(kind+'.regrasp'));pre=table(folder/(kind+'.preload'));h=table(folder/(kind+'.qualification'))
    ref=read(OUT/'标尺.json')['reference_Nm']
    observers=[]
    for r in reserve:
        if r['active']!='1'or r['valid']!='1'or r['alarm']=='1':continue
        j=int(r['turn']);idx=int(r['index']);a=next(z for z in lock if int(z['index'])==j)
        open0=next((z for z in closures if int(z['turn'])==j),None)
        if not open0:continue
        qa=next(z for z in h if int(z['turn'])==j)
        f0=float(a['open_N']);m0=float(a['open_Nm']);sm=float(a['sigma_Nm']);T=.55+3.*sm
        # The current controller samples the approach window strictly
        # after an observable half-thrust onset, or after the 3 s cap.
        # All measured times and packets come from the same 240 Hz clock.
        run=s[s[:,1]==j];ctrl=q[q[:,1]==j]
        assert len(ctrl)==len(run) and np.array_equal(ctrl[:,0],run[:,0])
        times=ctrl[:,3];early=np.flatnonzero((times<=3.)&(run[:,2]-f0>=.5*float(a['thrust_N'])))
        contact=times[early[0]]if len(early)else 3.
        loaded=run[times>contact]
        if len(loaded)<12:
            if 'approach_peak_Nm' in qa:assert float(qa['approach_peak_Nm'])==0.
            p0=0.
        else:_,p0=inputs(loaded,m0)
        b=s[s[:,1]==idx][:600];y1,p1=inputs(b,m0)
        assert len(b)==600
        k=600+24*int(qa['settle_blocks']);w=s[s[:,1]==idx][:k]
        arm=float(w[0,5]-np.mean(w[-24:,5]));assert abs(arm-float(r['arm_roll_deg']))<1.e-8
        energy=float(np.dot(np.deg2rad(-np.diff(w[:,5])),.5*(w[1:,3]+w[:-1,3])-m0))
        assert abs(energy-float(r['net_work_J']))<1.e-9
        work_limit=T*math.radians(max(0.,arm)+.2)
        motion=float(y1[180:360].mean());assert abs(motion-float(r['drive_Nm']))<1.e-9
        load_ref=ref+3*math.hypot(sm,sm)
        if 'approach_peak_Nm'in qa:
            assert abs(p1-float(qa['pulse_peak_Nm']))<1.e-8
            assert abs(p0-float(qa['approach_peak_Nm']))<1.e-8
            assert abs(load_ref-float(qa['required_Nm']))<1.e-8
        margins=dict(preload=max(p0,p1)-load_ref,moving=motion-T,work=energy-work_limit,
             balance=float(qa['balanced_capacity'])-.55)
        candidate=(open0['valid']=='1' and open0['balanced']=='1'and min(margins['preload'],margins['work'],margins['moving'])>0)
        if kind=='trace.csv'and 'approach_peak_Nm'in qa:assert candidate==bool(int(open0['original']))
        op=next(z for z in groups if z['index']==open0['open'])
        observers.append(dict(turn=j,probe=idx,observations=600,preload_until_s=float(contact),approach_samples=len(loaded),opening=int(open0['open']),measured_peaks=[p0,p1],torque_ref=load_ref,
           work_J=energy,min_work_J=work_limit,arm_roll_deg=arm,moving_Nm=motion,load_ref_Nm=T,margin=margins,
           proposed_before_camera=candidate,actual_permit=bool(int(open0['release'])),actual_views=int(open0['views']),
           stop_N=float(op['min_stop']),thread_N=float(op['min_thread']),hand_steps=int(op['hand_contact_steps'])))
    return dict(manifest=sha(log),sensing=sha(folder/(kind+'.sensing')),script=sha(Path(__file__)),
        reference=sha(OUT/'标尺.json'),data=observers,simulation_only=True)
def old(U):
    for p in sorted((U/'统一闭环/来源').glob('A_L??')):
        r=observe(p/'finish',p/'manifest.json','trajectory.csv')
        write(OUT/'原数据反证'/(p.name+'.json'),r)
        pred=[x for x in r['data']if x['proposed_before_camera']]
        print(p.name,len(r['data']),'proposed',[(x['turn'],round(x['stop_N'],3))for x in pred],
              'unseated',sum(x['stop_N']==0 for x in r['data']),'max unseated',max((max(x['measured_peaks']) for x in r['data']if x['stop_N']==0),default=0))
if __name__=='__main__':assert __debug__;old(Path(sys.argv[1]))
