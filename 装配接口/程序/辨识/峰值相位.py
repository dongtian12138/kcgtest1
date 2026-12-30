"""Compare force peaks at the original time and at the maximum of each
new trajectory. Extract synchronized pre-step flexure and contact evidence.
All motions are local held-input trajectories. There is no score here."""
import argparse,csv,sys,json
from pathlib import Path
import numpy as np,mujoco as mj
from scipy.spatial.transform import Rotation
from 整程 import read,sha
def run(trial,payload,ev):
    name=trial.name;folder=ev/'力峰步长';p=folder/(name+'.json');q=read(p)
    assert q['source']==sha(trial/'result.json') and q['name']==name and q['full_peak']and q['same_steps']
    assert q['frozen_controls']==sha(payload/'actions')
    assert sha(trial/'start/live.mjb')==read(trial/'manifest.json')['start/live.mjb']
    m=mj.MjModel.from_binary_path(str(trial/'start/live.mjb'))
    assert m.nq==30
    file=folder/(name+'_接触.csv');assert sha(file)==q['peak_contacts']
    bundle=folder/(name+'_窗口.npz');assert sha(bundle)==q['local_series']
    with file.open(encoding='utf-8-sig')as f:points=list(csv.DictReader(f))
    reports=[];hashes={};tracks=[]
    with np.load(bundle,allow_pickle=False)as a:
        for level in q['measured']:
            j=level['factor'];hz=level['hz'];dt=1./hz
            assert hz==7680*j
            path=payload/str(j)
            withfile=path/'digits.f32.hand'
            hand=np.memmap(withfile,'<f4','r').reshape(-1,3,18)
            raw=np.memmap(path/'2.f64','<f8','r').reshape(-1,22)
            data=a['peak_'+str(j)]
            assert len(data)==len(hand)==len(raw)==q['window_steps']*j
            assert np.array_equal(data,raw[:,[0,19,13,7,16,10,4]])
            assert np.isfinite(hand).all()and np.isfinite(data).all()
            hashes[j]=dict(finger=sha(withfile),sample=sha(path/'2.f64'))
            clock=(np.arange(len(data))+1)*dt+q['interval_s'][0]
            assert abs(clock-data[:,0]).max()<1.e-6
            tau=(clock-q['time_s'])*1000.
            for fi in [1,2,3]:
                force=data[:,fi];normal=data[:,fi+3];native=3-fi;index=fi-1
                step=int(force.argmax());t=float(data[step,0]);height=float(force[step])
                assert abs(height-level['maximum'][index])<1.e-7
                on=[item for item in points if int(item['factor'])==j and int(item['finger'])==fi]
                target=on[0]if on else None
                if not target:
                    assert height==0.;continue
                assert all(float(z['time_s'])==t for z in on)
                angle=hand[:,native,14].astype('d');rate=hand[:,native,17].astype('d')
                flex=(8,12,17)[native];assert m.jnt_qposadr[flex]==flex
                k=m.jnt_stiffness[flex]*1.e-6;damp=m.dof_damping[flex]*1.e-6
                assert abs(angle[step]-float(target['q'+str(flex)]))<1.e-8
                assert abs(float(target['q28'])-raw[max(0,step-1),2])<1.e-7 or step==0
                potential=.5*k*angle**2
                a0=max(0,step-round(hz*.001));a1=min(len(force),step+round(hz*.001)+1)
                avg=force.reshape(-1,j).mean(axis=1)
                row=dict(factor=j,Hz=hz,F=fi,peak_N=height,time_s=t,delta_ms=tau[step],
                    left_ms=(step+1)*1000.*dt,right_ms=(len(force)-step-1)*1000.*dt,
                    max_first5ms_N=force[:round(.005*hz)].max(),max_last5ms_N=force[-round(.005*hz):].max(),
                    max_same_bin_N=avg.max(),at_ref_bin_N=avg[int(round((q['time_s']-q['interval_s'][0])*7680))-1],
                    aligned_1ms_N=force[abs(tau)<=1.].max(),aligned_5ms_N=force[abs(tau)<=5.].max(),
                    aligned_10ms_N=force[abs(tau)<=10.].max(),mean_1ms_N=level['windows']['1ms_N'][index],
                    mean_10ms_N=level['windows']['10ms_N'][index],mean_100ms_N=level['windows']['100ms_N'][index],
                    force_norm_integral_Ns=force.sum()*dt,excess_above_30_Ns=np.maximum(0.,force-30.).sum()*dt,
                    above_30_ms=(force>30.).sum()*1000.*dt,pre_available_ms=step*1000.*dt,post_available_ms=(len(force)-1-step)*1000.*dt,
                    pre_window_used_ms=(step-a0)*1000.*dt,pre_window_complete=step>=round(hz*.001),
                    post_window_complete=(len(force)-1-step)>=round(hz*.001),
                    zero_in_pre_1ms=int(np.sum(force[a0:step]==0.))if step else None,
                    normal_sum_N=normal[step],flex_q_rad=angle[step],flex_w_rad_s=rate[step],flex_k_Nm_rad=k,
                    flex_b_Nms_rad=damp,pre_1ms_stored_peak_uJ=1.e6*potential[a0:step+1].max(),
                    preimpact_stored_uJ=1.e6*potential[step],preceding_step_release_uJ=1.e6*(potential[step-1]-potential[step])if step else None,
                    next_1ms_min_uJ=1.e6*potential[step:a1].min(),peak_rod_misfit_um=float(hand[:,native,13].max()),
                    contacts=len(on))
                Z=np.zeros(3);axisF=0.;axisT=0.
                for u in on:
                    v=np.array([float(u['q'+str(i)])for i in range(30)])
                    Q=Rotation.from_quat(v[[25,26,27,24]]).as_matrix()
                    F=np.array([float(u['f'+x+'_N'])for x in 'xyz']);Z+=F
                    N=np.array([float(u['n'+x])for x in 'xyz'])
                    site=Q.T@(np.array([float(u[x+'_mm'])for x in 'xyz'])-v[21:24])
                    axisF+=F@Q[:,2];axisT+=float(u['axis_torque_Nmm']) if u['body']=='sleeve'else 0.
                    local_F=Q.T@F
                    independent=-float(np.cross(site,local_F)[2])+float(u['couple_z_Nmm'])
                    assert abs(independent-float(u['axis_torque_Nmm']))<1.e-5
                    clip=site[2]+v[28]-.5
                    tracks.append(dict(factor=j,F=fi,body=u['body'],part=u['hand'],other=u['connector'],time_s=t,
                        normal_N=float(u['normal_N']),along_tool_N=F@Q[:,2],normal_axis=N@Q[:,2],
                        gap_um=float(u['gap_um']),prior_normal_mm_s=float(u['prior_velocity_mm_s']),
                        contact_radius_mm=float(np.hypot(*site[:2])),plane_from_ring_forward_mm=clip if u['body']=='sleeve'else None,
                        friction_ratio=float(u['tangential_N'])/float(u['normal_N']),moment_Nmm=float(u['axis_torque_Nmm'])))
                assert abs(np.linalg.norm(Z)-height)<1.e-7
                assert abs(sum(float(u['normal_N'])for u in on)-normal[step])<1.e-7
                assert abs(axisT-raw[step,[20,14,8][index]])<1.e-6
                row.update(axial_on_tool_N=axisF,sleeve_moment_Nmm=axisT)
                reports.append(row)
    out=ev/'峰值相位';out.mkdir(parents=True,exist_ok=True)
    tables={}
    for suffix,rows in [('',reports),('_受力点',tracks)]:
        file=out/(name+suffix+'.csv')
        with file.open('w',encoding='utf-8-sig',newline='')as f:
            w=csv.DictWriter(f,list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
        tables[file.name]=sha(file)
    fst=[z for z in reports if z['F']==q['kit_digit']]
    rec=dict(name=name,source=sha(p),model=q['model'],control=q['frozen_controls'],evidence=hashes,tables=tables,
           code=sha(Path(__file__)),peak_digit=q['kit_digit'],common_ref_s=q['time_s'],rows=fst,rescored=False,
           scope='Power is not inferred. Elastic energy is 0.5*k*q*q before integration. 30 N is descriptive. Reference-bin time is fixed across levels.')
    (out/(name+'.json')).write_text(json.dumps(rec,indent=1,ensure_ascii=False,allow_nan=False,default=lambda v:v.item())+'\n')
    for v in fst:print(name,v['factor'],np.round([v[k]if v[k]is not None else float('nan')for k in ('peak_N','delta_ms','at_ref_bin_N','mean_1ms_N','mean_100ms_N','axial_on_tool_N','preceding_step_release_uJ','above_30_ms')],4))
if __name__=='__main__':
    if not __debug__:raise SystemExit('verification requires assertions')
    p=argparse.ArgumentParser();p.add_argument('trial',type=Path);p.add_argument('payload',type=Path);p.add_argument('ev',type=Path)
    a=p.parse_args();run(a.trial.resolve(),a.payload.resolve(),a.ev.resolve())
