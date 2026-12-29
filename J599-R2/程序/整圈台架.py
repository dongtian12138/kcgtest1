"""Full angular tightening, zero-input release, reverse and separation. No manipulator.
Inputs are equipment examples, never ground truth or controller safety thresholds.
"""
from pathlib import Path
import os,json,numpy as np,csv,time,math,sys
from dataclasses import asdict,replace
from j599.dynamics import Setup,G,S,L,run,initial,experiment,start_angle,columns,fields_input,data
root=data.parent;folder=root/'验证/力学/整圈';folder.mkdir(exist_ok=True,parents=True)
def plain(k):return k.item()if isinstance(k,np.generic)else k
def csvfile(dest,rows):
    with dest.open('w',encoding='utf-8-sig')as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def save(name,r,t,p):
    idx=np.arange(len(r))+1
    C=np.column_stack([r[k]for k in columns]+[p[idx,i]for i in range(7)])
    path=folder/(name+'.csv')
    np.savetxt(path,C,delimiter=',',header=','.join(columns+fields_input),comments='',fmt='%.9g')
def branch(r,forward):
    # Geometric interval away from entry/runout and face-seal approach.
    # The statistic is unfiltered at the 1 ms recorder rate.
    m=(r.D>=11.0)&(r.D<=13.70)&((r.t<3.4)==forward)
    v=r.drive[m]*(1 if forward else -1)
    if len(v)<3:return dict(mean=np.nan,sd=np.nan,p95_p05=np.nan,count=0)
    return dict(mean=v.mean(),sd=v.std(),p95_p05=np.ptp(np.percentile(v,[5,95])),count=len(v))
def evaluate(cfg,n,name='',interval=.001,duration=3.,drive=None,write=False):
    t,p=experiment(duration,interval,**(drive or {}))
    tic=time.monotonic();r=run(p,cfg,interval=interval,substeps=n);sec=time.monotonic()-tic
    if write:save(name,r,t,p)
    hold=(r.t>=duration+.365)&(r.t<=duration+.60)
    engaged=r.normal_seat>0.
    fwd=branch(r,True);rev=branch(r,False)
    cover=r.D-r.setback-S['ring_front']-S['band_red'][1]
    d=dict(hold_min_red_coverage_mm=float(min(cover[hold])),
        smallest_nominal_metal_gap_mm=float(S['shoulder']-max(r.D)),version=cfg.variant,Hz=round(n/interval),
        first_shoulder_s=r.t[engaged][0]if engaged.any()else None,deepest_mm=r.D.max(),stop_N=r.peak_seat.max(),held_min_N=r.normal_seat[hold].min(),
        drift_um=np.ptp(r.D[hold])*1.e3,hold_nut_deg=np.rad2deg(np.ptp(r.theta[hold])),
        drive_hold_Nmm=max(abs(r.drive[hold])),last_depth_mm=r.D[-1],time_s=r.t[-1],
        rotation_deg=np.rad2deg(r.theta.max()-start_angle()),max_setback_mm=r.setback.max(),
        peak_inner_support_N=r.peak_inner_support_N.max(),cam_peak_N=r.peak_cam.max(),cam_peak_time_s=r.t[r.peak_cam.argmax()],cam_indent_um=r.overlap_um_cam.max(),
        thread_peak_N=r.peak_thread.max(),thread_indent_um=r.overlap_um_thread.max(),
        bearing_N=max(r.peak_front.max(),r.peak_back.max()),shoulder_indent_um=r.overlap_um_seat.max(),
        bearing_indent_um=max(r.overlap_um_front.max(),r.overlap_um_back.max()),
        peak_tight_drive_Nmm=r.peak_drive[r.t<duration+.5].max(),peak_reverse_drive_Nmm=r.peak_drive[r.t>=duration+.5].max(),
        fwd_mid_Nmm=fwd['mean'],rev_mid_Nmm=rev['mean'],fwd_ripple_Nmm=fwd['p95_p05'],rev_ripple_Nmm=rev['p95_p05'],
        fwd_sd_Nmm=fwd['sd'],rev_sd_Nmm=rev['sd'],fwd_samples=fwd['count'],rev_samples=rev['count'],
        peak_metal_N=r.peak_pin_axial.max(),hold_min_pairs=int(r.pin_pairs[hold].min()),max_pairs=int(r.pin_pairs.max()),
        peak_body_mm_s=r.peak_abs_speed.max(),peak_rad_s=r.peak_abs_omega.max(),drive_work_Nmm=r.input_work.sum(),
        turn_released=bool(np.max(r.D)>S['shoulder'] and r.normal_seat[hold].min()>0 and r.D[-1]<=0 and np.max(abs(r.drive[hold]))<1.e-8 and r.pin_pairs[hold].min()==(128 if cfg.populated else 0) and r.pin_pairs[-1]==0),
        substep_refinements=int(r.splits.sum()),maximum_newton_steps=int(r.iterations.max()))
    print(d['version'],n,round(sec,2),'cam,seat,thd,max v,reverse,stdevs,work',np.round([d[k] for k in ('cam_peak_N','stop_N','thread_peak_N','peak_body_mm_s','peak_reverse_drive_Nmm','fwd_sd_Nmm','rev_sd_Nmm','drive_work_Nmm')],4),flush=True)
    return {k:plain(v)for k,v in d.items()}
def sweep():
    results=[]
    for build,name in zip('ABC',('空孔','装孔','满针')):
        cfg=Setup.for_build(build)
        for n in (32,64,128,256,512,1024,2048,4096):
            results.append(evaluate(cfg,n,name,write=n==1024))
            csvfile(folder/'时间加密.csv',results)
    (folder/'配置.json').write_text(json.dumps(dict(A=asdict(Setup()),B=asdict(Setup(socket_metal=True)),C=asdict(Setup.for_build('C')),nominal_initial=initial(Setup()).tolist(),samples_s=.001,nominal_internal_hz=1024000,tightening_s=3.),indent=2))
    assert all(q['turn_released']for q in results)
if __name__=='__main__':sweep()
