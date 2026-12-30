"""Read the existing held-command refinements without further simulation.
Keep individual force maxima and time averages on their own finger and
clock, including diagnostic pre-bend, speed and positive contact count."""
from pathlib import Path
import numpy as np,json,sys,math,csv
from 整段复核 import sha,read,window
def examine(e,ev,doc):
    report=read(doc);tag=report['case'];act=report['stage']
    path=(e/'多窗'/tag/str(act))if 'shared_targets'in report else (e/'瞬态'/tag)
    loc=path/('peak_'+str(report['step_zero']))
    assert sha(loc/'event')==report['snapshot'] and sha(loc/'actions')==report['commands']
    records=[];witnesses=[];finger_keys=[3,2,1]
    for y in report['rows']:
        scale=int(y['factor']);rate=scale*7680;p=loc/str(scale)
        file=p/'2.f64';assert y['sha']==sha(file)
        t=np.fromfile(file,'<f8').reshape(-1,22)
        raw=np.fromfile(p/'digits.f32','<f4').reshape(-1,24)
        split=np.fromfile(p/'digits.f32.split','<f4').reshape(-1,3,8)
        hand=np.fromfile(p/'digits.f32.hand','<f4').reshape(-1,3,18)
        assert len(t)==len(raw)==len(split)==len(hand)
        assert np.max(abs(t[:,1]-1./rate))<1.e-10
        assert np.max(abs(t[:,[8,14,20]]*.001+split[:,:,2]+split[:,:,3]))<1.e-6
        assert np.max(abs(t[:,[7,13,19]]-np.linalg.norm(raw[:,15:].reshape(-1,3,3).astype(float),axis=2)))<1.e-5
        for channel,finger in enumerate(finger_keys):
            g=t[:,4+channel*6:10+channel*6];s=split[:,channel];ctrl=raw[:,channel+3];z=hand[:,channel]
            k=int(np.argmax(g[:,3]));peak=g[k,3];assert abs(peak-y['peak_N'][finger-1])<1.e-9
            assert np.allclose(g[:,0],g[:,1])and not np.any(g[:,5])
            n=round(rate*.00025);a=max(0,k-n);b=min(len(g),k+n+1)
            # Integer division follows the actuator command that produced
            # each sub-step, including the last sub-step at a tick boundary.
            bucket=k//scale;lo=max(0,bucket-1);hi=min(len(g)//scale,bucket+2)
            mean=g[:,3].reshape(-1,scale).mean(1)
            count=s[:,7];i=slice(a,b)
            values=dict(factor=scale,rate_Hz=rate,kit=finger,step=k,command_step=report['start_step']+bucket,
               t_s=float(t[k,0]),window_ms=(k+1)*1000./rate,peak_N=peak,peak_ms_N=y['average_peak_1ms_N'][finger-1],
               peak_10ms_N=y['average_peak_10ms_N'][finger-1],normal_N=g[k,0],point_max_N=g[k,2],
               points=int(count[k]),normal_moment_Nm=-float(s[k,2]),tangent_moment_Nm=-float(s[k,3]),
               net_moment_Nm=float(g[k,4]*.001),tangent_N=float(s[k,4]),friction_capacity_N=float(s[k,5]),
               measured_drive_simulation_only_Nm=float(ctrl[k]),pre_root_bend_rad=float(z[k,14]),
               actuator_speed_rad_s=float(z[k,15]),root_rate_rad_s=float(z[k,17]),
               neighborhood_start=a,neighborhood_exclusive=b,min_positive_count=int(min(count[i])),max_positive_count=int(max(count[i])),
               zero_samples=int(np.count_nonzero(count[i]==0.)),drive_min_Nm=float(ctrl[i].min()),drive_max_Nm=float(ctrl[i].max()),
               root_bend_min_rad=float(z[i,14].min()),root_bend_max_rad=float(z[i,14].max()),
               bucket_means_N=mean[lo:hi].tolist(),bucket_peak_ordinal=int(bucket-lo),
               force_norm_integral_Ns=y['impulse_Ns'][finger-1],integrated_force_magnitude_Ns=float(np.linalg.norm(raw[:,15+channel*3:18+channel*3].astype(float).sum(0))/rate))
            records.append(values)
            if scale in (1,16,64):
                for step in range(a,b):
                    witnesses.append([scale,finger,step,round((step-k)*1.e6/rate,6),g[step,3],int(count[step]),g[step,0],
                         g[step,2],-s[step,2],-s[step,3],ctrl[step],z[step,14],z[step,15],z[step,17]])
        print(tag,scale,[(v['kit'],round(v['peak_N'],2),v['points'],v['zero_samples'],round(v['drive_max_Nm']-v['drive_min_Nm'],4))for v in records[-3:]],flush=True)
    out=ev/'分指细化';out.mkdir(exist_ok=True,parents=True);f=out/(tag+'.csv')
    with f.open('w')as fp:
        w=csv.writer(fp,lineterminator='\n');w.writerow(['factor','finger','substep','relative_us','resultant_N','points','normal_N','single_normal_N','normal_Nm','tangent_Nm','actuator_Nm','root_bend_rad','joint_rad_s','root_rad_s'])
        w.writerows(witnesses)
    b=dict(trial=tag,action=act,source=sha(doc),command_period_us=1.e6/7680,entries=records,table=sha(f),program=sha(Path(__file__)),score_modified=False)
    f.with_suffix('.json').write_text(json.dumps(b,indent=1,allow_nan=False,ensure_ascii=False)+'\n')
if __name__=='__main__':
    assert __debug__;e,ev=map(Path,sys.argv[1:3])
    for doc in sorted((ev/'瞬态').glob('*_peak_*.json')):examine(e,ev,doc)
