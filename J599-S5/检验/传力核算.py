"""Cross-check saved force paths across solver revisions without solving new cases."""
from pathlib import Path
import numpy as np
import argparse,hashlib,json,csv
root=Path(__file__).resolve().parents[1]
V=root/'验证'
def read(p):return json.loads(p.read_text())
def harray(a):return hashlib.sha256(a.tobytes()).hexdigest()
def digest(f):
 with f.open('rb')as a:return hashlib.file_digest(a,'sha256').hexdigest()
def dump(f,obj):f.write_text(json.dumps(obj,indent=2,ensure_ascii=False,default=float,allow_nan=False)+'\n')
def out(f,data):
 with f.open('w',encoding='utf-8-sig',newline='')as fp:
    w=csv.DictWriter(fp,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
def field(q,cols):
 return {k:q[k]for k in cols}
def stats(k,grid,hz,folder,reference):
 p=folder/f'{k}_{hz}.npz'
 with np.load(p,allow_pickle=False)as z:
    a=z['trace'];u=z['waveform']
    assert np.array_equal(u,reference)
 q=read(p.with_suffix('.json'))
 assert q['trajectory_sha256']==harray(a) and q['nominal_schedule_sha256']==harray(u)
 assert not q['warnings'] and np.isfinite(a).all()
 assert np.max(a[:,29])<1e-5 and np.max(a[:,44])<1.e-6
 seat=np.flatnonzero(a[:,7]>0)[0];b=a[:seat];idx=round(.1*hz)
 k100=np.convolve(b[:,5],np.ones(idx)/idx,'valid')
 before=b[b[:,1]>=14.95];assert len(before)>5
 v=np.diff(before[:,77:79],axis=0)*hz
 velocity=v[:,0];w=before[:,79:83];m,n=w[:-1],w[1:]
 omega=2*hz*(-n[:,:1]*m[:,1:]+m[:,:1]*n[:,1:]-np.cross(n[:,1:],m[:,1:]))
 # Angular work balance: cam-normal alone is a subset of the total cam moment.
 closure=a[:,5]+a[:,46:49].sum(1)-a[:,53]-a[:,54];diff=np.max(np.abs(closure))
 assert diff<1.e-5
 rec=dict(case=k,formulation=grid,frequency=hz,steps=len(a),reached=bool(q['reached_stop']),held=bool(q['hold_observed']),exited=bool(q['withdrawn']),
    preseat_peak_Nm=max(b[:,5]),rolling_peak_Nm=max(k100),rolling_window_ms=1000*idx/hz,postseat_peak_Nm=max(a[seat:,5]),
    lowest_stop_N=q['min_hold_seat_N'],unwind_peak_Nm=q['unwind_peak_Nm'],D_zone_start_mm=14.95,zone_ms=len(before)*1000/hz,
    zone_drive_Nm=before[:,5].mean(),zone_thread_Nm=-before[:,46].mean(),zone_front_Nm=-before[:,47].mean(),zone_cam_Nm=-before[:,48].mean(),
    zone_strip_N=before[:,51].mean(),zone_pins_N=before[:,49].mean(),zone_seal_N=before[:,50].mean(),zone_press_N=before[:,63].mean(),
    lateral_velocity_rms_mm_s=np.sqrt(np.mean(np.sum(v*v,axis=1))),tilt_speed_rms_rad_s=np.sqrt(np.mean(np.sum(omega[:,:2]**2,axis=1))),
    vx_lag1_correlation=np.corrcoef(velocity[:-1],velocity[1:])[0,1],moment_balance_max_Nm=diff,
    max_pressure_iter=int(max(a[:,28])),max_pressure_residual_N=max(a[:,29]),trace_sha=harray(a))
 return a,rec
def energy(k,hz,a):
 assert a.shape[1]==108 and np.all(a[:,107]==0.) and min(a[:,104])>=0 and max(a[:,104])<=(292 if k=='C'else 36)
 x={}
 for tag,j,l,m in [('strip',96,105,100),('jaw',98,106,101)]:
    work=a[:,j];du=a[:,j+1];U=a[:,l]
    mismatch=np.max(np.abs(U-np.cumsum(du)))
    loss=np.sum(work+du)
    assert min(U)>=0 and mismatch<1.e-10 and loss<=1.e-10
    assert max(a[:,m])<1.e-8
    x.update({tag+'_sum_work_mJ':work.sum()*1000,tag+'_dissipated_mJ':-loss*1000,tag+'_max_stored_mJ':max(U)*1000,
         tag+'_positive_steps_nJ':np.maximum(0.,work+du).sum()*1.e9,tag+'_worst_site_nJ':max(a[:,m])*1.e9,
         tag+'_sum_dU_error_J':mismatch})
 assert max(a[:,102])<1e-7 and max(a[:,103])<1e-5
 return dict(case=k,hz=hz,max_active_springs=int(max(a[:,104])),max_disconnected_N=max(a[:,107]),cone_excess_N=max(a[:,102]),
      local_law_error_N=max(a[:,103]),**x)
def compare_hold(k,kind,base):
 label=k+'_'+kind
 p=base/'长保持'/(label+'.npz');z=np.load(p,allow_pickle=False);a=z['trace'];assert len(z['channels'])==108
 q=read(p.with_suffix('.json'));assert sha_ok(q,a,k,base)
 r=base/('限扭/'+k+'_150.npz' if kind=='150' else '三维/'+k+'_7680.npz')
 with np.load(r,allow_pickle=False) as run:
    s=run['trace'];b=s if kind=='150'else s[4*7680:round(5.094*7680)]
 assert np.array_equal(a[:len(b)],b) and np.all(np.isfinite(a))
 w=a[a[:,0]>=4.854];idx=np.flatnonzero(w[:,7]<=0)
 assert not np.any(w[:,5]) and not np.any(w[:,26])
 assert max(w[:,29])<1e-5 and max(w[:,107])==0.
 assert min(w[:,7])==q['whole_min_N'] and len(idx)==q['steps_open']
 return dict(case=k,drive=kind,common_steps=len(b),seconds=q['elapsed_s'],zero_peak_Nm=max(abs(w[:,5])),min_thread_N=min(w[:,6]),min_pairs=int(min(w[:,8])),
      stop_0_N=w[0,7],min_230ms_N=q['window_min_N'],min_2s_N=min(w[:,7]),end_N=w[-1,7],first_zero_s=q['first_zero_after_s'],net_nut_deg=q['sleeve_angle_change_deg'],
      net_body_um=q['unload_drift_mm']*1000,held_2s=q['keeps_metal_contact'])
def sha_ok(q,a,k,base):
 return q['source_sha256']==digest(base/'限扭'/(k+'_4秒.npz'))and q['trace_sha256']==harray(a)and q['script_sha256']==digest(root/'检验/延长保持.py')
def first_seen(v,pressure):
 x=v/'差异定位';a=np.load(x/'无微滑记忆/三维/A_3840.npz')['trace'];b=np.load(x/'压力迭代/A_3840.npz')['trace']
 j=int(a[:,29].argmax());assert int(a[j,28])==64 and len(np.flatnonzero(a[:,29]>.001))==1
 assert np.array_equal(a[:j],b[:j]) and b[j,28]>64 and max(b[:,29])<1.e-5
 z=np.load(x/'压力迭代/回放.npz');assert np.array_equal(z['previous'],a[21120:21185])and np.array_equal(z['trace'],b[21120:21185])
 dump(pressure/'起松迭代.json',dict(first_unconverged_step=j,time_s=a[j,0],prefix_steps=int(j),initial_iterations=int(a[j,28]),
    extended_iterations=int(b[j,28]),initial_residual_N=a[j,29],corrected_residual_N=b[j,29],initial_metal_error_N=a[j,30],
    corrected_metal_error_N=b[j,30],extended_full_run_max_miss_N=max(b[:,29]),short_replay_same=True))
def gather(dest):
 dest.mkdir(exist_ok=True,parents=True)
 reference=np.load(V/'同驱动对照/第四版原输入.npz',allow_pickle=False)['waveform']
 ext=[];comparison=[];audit=[];dynamics=[];allforces=[];holds=[]
 modes=[('无插芯切向记忆 12 区',V/'差异定位/无微滑记忆/三维'),('有记忆 12 区',V/'离散/十二区/三维'),('第五版 48 区',V/'三维')]
 for k in 'ABC':
    h=read(V/f'同驱动对照/{k}_第四版.json');d=h['record']
    assert d['nominal_schedule_sha256']==harray(reference)
    f=read(V/f'同轴/{k}_同轴.json')
    s=read(V/f'三维/{k}_7680_读数.json')
    for name,folder in modes:
        a,t=stats(k,name,7680,folder,reference)
        dynamics.append(t)
    comparison.append(dict(case=k,scenario='same 7-channel drive, changes include complete model revisions',
        S4_peak_Nm=d['preseat_peak_Nm'],S4_100ms_Nm=h['peak100_before_stop_Nm'],S4_holding_N=d['min_hold_seat_N'],
        S4_raw_slow_deg=' / '.join(f'{u:.3f}'for u in d['in_motion_lowspeed_events']),
        S5_peak_Nm=t['preseat_peak_Nm'],S5_100ms_Nm=t['rolling_peak_Nm'],S5_holding_N=t['lowest_stop_N'],
        S5_peak_difference_percent=100*(s['preseat_Nm']/d['preseat_peak_Nm']-1),S5_3D_vs_coax_percent=100*(s['preseat_Nm']/f['preseat_peak_Nm']-1),
        S5_loaded_deg=' / '.join(f"{v['from_deg']:.3f}"for v in s['loaded_rear']),
        S5_raw_slow_deg=' / '.join(f"{v['angle_deg']:.3f}"for v in s['unwind_low']),waveform_sha=harray(reference)))
    audit.append(energy(k,7680,a))
    # Compare a rolling torque on both sides, plus the time above the archived optimistic 100 ms bound.
    from_file=lambda f:list(csv.DictReader(f.open(encoding='utf-8-sig')))
    for row in from_file(V/'抓持/传矩窗口.csv'):
        if float(row['window_ms'])!=100:continue
        upper=float(row['max_at_fixed_normal_Nm']);record=float(row['actual_peak_Nm']);pre=a[:s['first_stop_step']]
        avg=np.convolve(pre[:,5],np.ones(768)/768,'valid')
        ext.append(dict(case=k,action=row['action'],bench_nm=max(avg),historic_nm=record,limit_same_axial_nm=float(row['max_at_fixed_axial_Nm']),
           upper_free_nm=upper,ratio_to_upper=max(avg)/upper,change_from_record_nm=max(avg)-record,largest_gap_to_upper_nm=max(avg)-upper))
    for p in s['limits']:
        start=np.load(V/'限扭'/(k+'_4秒.npz'),allow_pickle=False)
        assert start['trajectory_prefix_sha256'].item()==harray(a[:4*7680]);assert not start['history'].any()
    holds.append(compare_hold(k,'自由',V))
    if (V/f'长保持/{k}_150.npz').exists():holds.append(compare_hold(k,'150',V))
    # Marching time and input comparisons in identical depth sectors.
    for low,hi in [(8.95,9.50),(10.2,11.5),(11.8,13.4),(13.4,14.56),(14.6,14.8),(14.8,14.95),(14.95,15.0114)]:
        pre=a[:s['first_stop_step']];z=pre[(pre[:,1]>=low)&(pre[:,1]<hi)]
        if len(z)==0:continue
        allforces.append(dict(case=k,low_mm=low,high_mm=hi,samples=len(z),mean_drive_Nm=z[:,5].mean(),peak_drive_Nm=max(z[:,5]),
            thread_resist_Nm=-z[:,46].mean(),front_resist_Nm=-z[:,47].mean(),cam_resist_Nm=-z[:,48].mean(),
            strip_N=z[:,51].mean(),pins_N=z[:,49].mean(),lip_N=z[:,95].mean(),annular_N=z[:,94].mean(),
            guide_normal_N=z[:,19].mean(),front_axial_N=z[:,63].mean(),rpm_abs=np.mean(abs(z[:,4]))*30/np.pi))
 for hz in (3840,15360):
    for j,(name,folder)in enumerate(modes):
        if hz==3840 and j==0:folder=V/'差异定位/压力迭代'
        a,t=stats('A',name,hz,folder,reference);dynamics.append(t)
    audit.append(energy('A',hz,a))
 # The 200° reversal also has an independent prefix.
 t=np.load(V/'三维换向/来向.npz',allow_pickle=False)
 assert harray(np.load(V/'三维/A_7680.npz')['trace'][:2*7680+1920])==t['trajectory_prefix_sha256'].item()
 q=read(V/'三维换向/实牙换向.json');z=np.load(V/'三维换向/实牙换向.npz',allow_pickle=False)
 r=z['reverse'];end=z['approach'][-1];assert q['source_sha']==digest(root/'检验/换向实牙.py')
 assert q['source']==digest(V/'三维换向/来向.npz')
 assert abs(np.degrees(end[3]-r[-1,3])-q['overall_deg'])<1e-9 and abs(q['hold_s']-10.)<1e-10
 assert abs(q['switch_mm']-q['nominal_flank_gap_mm'])<.005
 first_seen(V,dest)
 out(dest/'力路与离散.csv',dynamics);out(dest/'第四与第五版.csv',comparison);out(dest/'保持两秒.csv',holds)
 out(dest/'滑移与储能.csv',audit);out(dest/'同窗传矩.csv',ext);out(dest/'分深度力矩.csv',allforces)
 print('Validated input, three stages of the thread/contact tests, stored shear history and two-second releases.',len(dynamics),len(holds))
if __name__=='__main__':
 if not __debug__:raise RuntimeError('assertions required')
 p=argparse.ArgumentParser();p.add_argument('--dest',type=Path,required=True)
 gather(p.parse_args().dest)
