"""The same finite stiffness drive on four configurations. 1 g; prealigned.
Time from the first thread load to covering the band and first metal contact
are deliberately kept separate. No certification or robot controller here.
"""
from pathlib import Path
import sys,json,csv,numpy as np
from dataclasses import asdict
root=Path(__file__).resolve().parents[1]
sample='--sample' in sys.argv
sys.path[:0]=[str(root.parent/k/'模型')for k in ('J599-S3'if sample else 'J599-R2','TE-D38999-J35-M3')]
from j599 import dynamics as J
from te38999 import dynamics as T
out=root/('验证/三次/双向慢转'if sample else '验证/双向慢转')
def times(v):return [float(t)for t in v]
def once(key,n=256,duration=8.,keep=False):
    dyn=T if key=='TE' else J
    cfg=T.Setup() if key=='TE' else J.Setup.for_build(key)
    ts,u=dyn.experiment(duration,.001)
    r=dyn.run(u,cfg,interval=.001,substeps=n)
    s=dyn.S
    cov=r.D-r.setback-s['ring_front']-s['band_red'][1]
    mask1=r.t<duration+.34
    mask2=r.t>=duration+.63
    hold=(r.t>=duration+.365)&(r.t<duration+.60)
    close=np.flatnonzero(cov>=0)
    contact=np.flatnonzero(r.normal_thread>0)
    loaded=np.flatnonzero(r.normal_seat>0)
    assert len(close) and len(contact) and len(loaded)and not np.max(abs(r.drive[hold]))
    assert r.D[-1]<0 and r.pin_pairs[-1]==0 and r.normal_seat[hold].min()>0.
    assert int(r.pin_pairs[hold].min())==(128 if key in ('TE','C') else 0)
    a,b,c=contact[0],close[0],loaded[0]
    forward=np.arange(a,b+1)
    reverse=np.where(mask2&(r.t<=r.t[contact[-1]]))[0]
    if keep:
        v=np.c_[r.t,r.D,r.setback,np.rad2deg(r.theta-r.theta[0]),r.omega,cov,r.drive*.001,r.peak_drive*.001,r.normal_thread,r.normal_seat,r.lip,r.seal,r.pin_axial,r.pin_pairs]
        np.savetxt(out/(key+'.csv'),v,header='time_s,body_mm,play_mm,degrees,speed_rad_s,cover_mm,drive_mean_Nm,drive_abs_peak_Nm,thread_N,seat_N,lip_N,perimeter_N,pin_axial_N,pairs',fmt='%.9g',delimiter=',',comments='')
    q=dict(model=key,Hz=n*1000,duration_s=duration,first_thread_s=r.t[a],red_first_s=r.t[b],seat_first_s=r.t[c],
       first_red_body_mm=r.D[b],remaining_to_metal_at_red_mm=s['shoulder']-r.D[b],
       thread_to_first_red_s=r.t[b]-r.t[a],unwind_to_last_thread_s=r.t[contact[-1]]-(duration+.77),
       actual_angle_deg_at_seat=np.rad2deg(r.theta[c]-r.theta[a]),peak_drive_to_first_red_Nm=.001*r.peak_drive[forward].max(),
       peak_drive_to_metal_Nm=.001*max(r.peak_drive[a:c+1]),peak_couple_complete_Nm=.001*max(r.peak_drive[mask1]),
       peak_reverse_with_regrasp_Nm=.001*max(r.peak_drive[reverse]),
       peak_reverse_from_command_Nm=.001*max(r.peak_drive[(r.t>=duration+.77)&(r.t<=r.t[contact[-1]])]),
       first_seat_N=r.normal_seat[c],hold_min_seat_N=min(r.normal_seat[hold]),min_held_pairs=int(min(r.pin_pairs[hold])),
       max_drive_after_release_Nm=.001*max(abs(r.drive[hold])),final_mm=r.D[-1],cleared_pairs=int(r.pin_pairs[-1]),energy_J=.001*r.input_work.sum())
    print(key,n,'duration/engagement/uncoupling, band depth, tightening peak before red, complete, release',np.round([q[k]for k in ['duration_s','thread_to_first_red_s','unwind_to_last_thread_s','first_red_body_mm','peak_drive_to_first_red_Nm','peak_couple_complete_Nm','peak_reverse_with_regrasp_Nm']],6),flush=True)
    return {k:v.item()if isinstance(v,np.generic)else v for k,v in q.items()}
if __name__=='__main__':
    out.mkdir(exist_ok=True,parents=True)
    rows=[]
    for k in ('A','B','C','TE'):
        for n in [128,256,512]:
            rows.append(once(k,n,8.,keep=n==256))
        with (out/'同轴8秒.csv').open('w',encoding='utf-8-sig')as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
