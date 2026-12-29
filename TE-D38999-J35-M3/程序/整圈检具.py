"""Load, hold, reverse and separate. Coaxial fixture only. No object pose or screw pitch commands."""
from pathlib import Path
import sys,csv,json,time
import numpy as np
from dataclasses import asdict,replace
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'模型'))
from te38999.dynamics import Setup,G,S,run,initial,experiment,start_angle,columns,fields_input,data,Rig
out=data.parent/'验证/力学/整圈';out.mkdir(exist_ok=True,parents=True)
def write(dest,items):
    with (out/dest).open('w',encoding='utf-8-sig',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(items[0]),lineterminator='\n')
        w.writeheader();w.writerows(items)
def check(c,n,duration=3.,save=False):
    t,p=experiment(duration)
    r=run(p,c,substeps=n)
    hold=(r.t>=duration+.365)&(r.t<duration+.60)
    engaged=r.normal_seat>0.;react=r.normal_thread>0.
    if save:
        np.savetxt(out/('完整记录.csv' if duration==3. else '慢速记录.csv'),np.column_stack([r[k]for k in columns]+[p[1:len(r)+1,i]for i in range(7)]),
          delimiter=',',header=','.join(columns+fields_input),comments='',fmt='%.9g')
    m=r.t<duration+.40
    cover=r.D-r.setback-S['ring_front']-S['band_red'][-1]
    red=np.flatnonzero(cover>0)
    h=r.t<duration+.34
    f=dict(variant=c.lock_file,shear_MPa=c.G_lip,mu_thread=c.mu_thread,mu_leaf=c.mu_pin,
       dt_s=.001/n,Hz=n*1000,drive_duration_s=duration,first_loaded_thread_s=(r.t[react][0]if react.any()else None),
       first_seat_s=r.t[engaged][0] if engaged.any()else None,
       red_first_s=(r.t[red[0]]if len(red)else None),red_first_depth_mm=(r.D[red[0]] if len(red)else None),
       max_depth_mm=r.D.max(),peak_shoulder_N=r.peak_seat.max(),thrust_N=r.peak_bearing.max(),peak_thread_N=r.peak_thread.max(),
       peak_drive_tight_Nmm=r.peak_drive[m].max(),peak_drive_loose_Nmm=r.peak_drive[~m].max(),peak_brake_only_Nmm=r.peak_clutch.max(),
       peak_pin_axial_N=r.peak_pin_axial.max(),minimum_thread_gap_mm=min(r.thread_gap),
       max_body_speed_mm_s=r.peak_abs_speed.max(),peak_rad_s=r.peak_abs_omega.max(),peak_setback_mm=r.setback.max(),
       hold_min_N=r.normal_seat[hold].min(),hold_min_pairs=int(r.pin_pairs[hold].min()),hold_drive_Nmm=abs(r.drive[hold]).max(),
       hold_drift_deg=np.rad2deg(np.ptp(r.theta[hold])),hold_drift_um=1.e3*np.ptp(r.D[hold]),
       hold_min_red_cover_mm=cover[hold].min(),turn_deg=np.rad2deg(r.theta[h].max()-start_angle()),
       input_work_Nmm=r.input_work.sum(),end_s=r.t[-1],end_depth_mm=r.D[-1],end_sleeve_mm=r.D[-1]-r.setback[-1],
       end_pairs=int(r.pin_pairs[-1]),splits=int(r.splits.sum()),worst_iter=int(r.iterations.max()))
    f['couple_hold_clear']=bool(f['hold_min_N']>0 and f['hold_min_pairs']==128 and f['hold_drive_Nmm']==0. and
                                  f['end_depth_mm']<0 and f['end_sleeve_mm']<0 and f['end_pairs']==0)
    print(c.lock_file,c.G_lip,c.mu_thread,n,duration,'peak seat & thread, min hold, last depth',*[round(f[k],5)for k in ('peak_shoulder_N','peak_thread_N','hold_min_N','end_depth_mm')],flush=True)
    return f
def main():
    c=Setup();t,p=experiment(3.)
    ref=run(p,c,substeps=64);a=Rig(c,substeps=64)
    q=[];i=0
    for j in (13,57,1539,2001,2622,3040,3132,3299,3500,3712,3941,4129,4357,4516,4621,5531,len(ref)):
        q.append(a.advance(p[i:j+1]));i=j
    err={k:float(np.max(abs(ref[k]-np.concatenate([v[k]for v in q]))))for k in columns}
    assert max(err.values())<1.e-10
    (out/'边界连续性.json').write_text(json.dumps(dict(n=len(ref),errors=err),indent=2))
    (out/'输入与材料.json').write_text(json.dumps(dict(config=asdict(c),initial=initial().tolist(),sample_time_s=.001,default_drive_s=3.),indent=2))
    study=[]
    for n in (32,64,128,256,512,1024,2048,4096):
        study.append(check(c,n,save=n==1024));write('时间加密.csv',study)
    assert all(x['couple_hold_clear']for x in study)
    v=[check(replace(c,lock_file=name),128)for name in ('ratchet','same_phase','roller','m2_pitch')]
    write('机构对照.csv',v)
    w=[check(replace(c,G_lip=G,G_ring=G,mu_thread=mu),128)for G in (.6,1.,1.4)for mu in (.08,.12,.20)]
    write('材料对照.csv',w)
    write('慢速对照.csv',[check(c,256,duration=8.,save=True)])
if __name__=='__main__':main()
