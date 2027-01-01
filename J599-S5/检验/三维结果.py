"""Independent full-step re-read. No simulator calls, no event editing.
'Ramp' is force-bearing contact on a real rear rise. A long low speed
interval is counted separately and may occur on the flat or on rubber.
"""
import sys,json,math,argparse,csv,hashlib
from pathlib import Path
import numpy as np
from 空间边界 import archived
root=Path(__file__).resolve().parents[1];V=root/'验证'
def read(f):return json.loads(f.read_text())
def sha(f):
 with f.open('rb')as fp:return hashlib.file_digest(fp,'sha256').hexdigest()
def dump(p,q):p.write_text(json.dumps(q,ensure_ascii=False,indent=2,default=float,allow_nan=False)+'\n')
def csvout(p,g):
 with p.open('w',encoding='utf-8-sig',newline='')as f:
    w=csv.DictWriter(f,fieldnames=list(g[0]));w.writeheader();w.writerows(g)
def windows(mask):
 return np.flatnonzero(np.diff(np.r_[False,mask,False])).reshape(-1,2)
def summarize(z,hz,T=4.484):
    t=z[:,0];j=np.flatnonzero(t>=T+.77)[0];stop=np.flatnonzero(z[:,7]>0.)[0];touch=np.flatnonzero(z[:,6]>0.)[0]
    last=np.flatnonzero(z[:,6]>0.)[-1]
    back=np.degrees(z[j-1,3]-z[:,3]);rel=np.degrees(z[j-1,20]-z[:,20])
    drive=-z[:,5];spec=read(root/'模型/spec.json');r=spec['ratchet']
    cycle=np.floor((np.degrees(z[:,67])+r['phase_deg']+45.)/90.).astype(int)
    first_back=np.flatnonzero((z[:,64]>1.e-4)&(np.arange(len(z))>=j))
    ramps=[];fresh=[]
    for ix in np.unique(cycle[j:])[::-1]:
        allids=np.flatnonzero((np.arange(len(z))>=j)&(cycle==ix)&(z[:,11]>1.e-5))
        if not len(allids):continue
        for aligned,ids in [(True,allids[allids<=last]),(False,allids[allids>last])]:
            if not len(ids):continue
            # All contact fragments of one geometric feature stay grouped.
            p=ids[0];q=ids[-1];peak=ids[int(drive[ids].argmax())]
            slow=windows(abs(z[p:q+1,4])<.05*1.55)
            lag=0 if not len(slow)else np.max(slow[:,1]-slow[:,0])*1000/hz
            a=dict(first_step=int(p),last_step=int(q),peak_step=int(peak),start_s=t[p],end_s=t[q],cw_index=int(ix),from_deg=back[p],relative_start_deg=rel[p],to_deg=back[q],peak_angle_deg=back[peak],entry_depth_mm=z[p,1],
                peak_drive_Nm=drive[peak],peak_contact_N=max(z[ids,11]),peak_axial_N=max(z[ids,65]),peak_resistance_Nm=max(z[ids,48]),peak_cam_normal_Nm=max(z[ids,45]),
                old_dwell_ms=lag,active_ms=len(ids)*1000/hz,peak_thread_N=max(z[ids,6]),min_play_mm=min(z[ids,2]),pin_pairs_at_entry=z[p,8],
                contact_groups=1+int(sum(np.diff(ids)>1)))
            (ramps if aligned else fresh).append(a)
    fwd=[]
    for u,b in windows((t>=.19)&(np.arange(len(z))<stop)&(z[:,11]>1e-5)):
        fwd.append(dict(s0=t[u],s1=t[b-1],peak_N=max(z[u:b,11]),x_mm=z[u,2],angle_deg=np.degrees(z[u,3]-z[0,3]),max_drive_Nm=max(z[u:b,5])))
    def low(a,b,f,ms,forward=False):
        rows=[]
        for s,e in windows(abs(z[a:b,4])<1.55*f):
            if s==0 or e>=b-a or (e-s)*1000+1e-7<ms*hz:continue
            w=z[a+s:a+e];c=a+s
            angle=np.degrees(z[c,3]-z[0,3])if forward else back[c]
            rows.append(dict(step=int(c),time_s=z[c,0],angle_deg=angle,duration_ms=1000*(e-s)/hz,cam_N=max(w[:,11]),flat_N=max(w[:,64]-w[:,65]),seal_N=max(abs(w[:,50])),input_Nm=max(abs(w[:,5])),
                             on_ramp=bool(max(w[:,11])>1.e-5)))
        return rows
    lows=low(j,last+1,.05,10)
    sensitivities=[]
    for speed in [.025,.05,.10]:
        for ms in (5,10,15):
            items=low(j,last+1,speed,ms)
            sensitivities.append(dict(fraction_of_1_55=speed,duration_ms=ms,n=len(items),on_ramp_count=sum(u['on_ramp']for u in items)))
    # Time-weighted decomposition, not an arbitrary number of thresholded samples.
    pre=(np.arange(len(z))<stop)&(z[:,1]>=14.95)
    q=z[pre];balance=z[:,5]+z[:,46:49].sum(1)-z[:,53]-z[:,54]
    hold=(t>=T+.37)&(t<=T+.60)
    shoulder=stop;ii=np.flatnonzero(np.arange(len(z))<=last)
    chem=np.flatnonzero((np.arange(len(z))>j)&(z[:,1]>14.35)&(z[:,1]<14.75))
    neg=chem[np.argmin(z[chem,95])]if len(chem)else j
    zone=dict(n_steps=len(q),duration_s=len(q)/hz,input_Nm=q[:,5].mean(),thread_Nm=-q[:,46].mean(),thrust_Nm=-q[:,47].mean(),rear_cam_Nm=-q[:,48].mean(),
              net_Nm=(q[:,5]+q[:,46:49].sum(1)).mean(),pin_N=q[:,49].mean(),seal_N=q[:,50].mean(),emi_N=q[:,51].mean(),bore_N=q[:,52].mean())
    return dict(hz=hz,steps=len(z),seconds=t[-1],first_thread_step=int(touch),first_stop_step=int(stop),start_reverse_step=int(j),last_thread_step=int(last),first_thread_mm=z[touch,1],
        first_thread_datum_mm=z[touch,1]-z[touch,2],first_stop_mm=z[stop,1],first_stop_s=t[stop],first_stop_deg=np.degrees(z[stop,3]-z[touch,3]),
        preseat_Nm=max(z[:stop,5]),into_stop_Nm=max(z[:stop+1,5]),after_stop_Nm=max(z[stop:j,5]),max_reverse_Nm=max(drive[j:]),start_peak_Nm=max(drive[j:][back[j:]<=5.]),
        min_hold_shoulder_N=min(z[hold,7]),min_hold_thread_N=min(z[hold,6]),min_hold_pairs=int(min(z[hold,8])),max_hold_drive_Nm=max(abs(z[hold,5])),
        hold_duration_s=.23,first_back_deg=back[first_back[0]]if len(first_back)else None,last_thread_deg=back[last],exit_deg=back[-1],
        final_depth_mm=z[-1,1],final_sleeve_mm=z[-1,1]-z[-1,2],final_thread_N=z[-1,6],final_pairs=int(z[-1,8]),
        range_x_mm=[min(z[:,2]),max(z[:,2])],max_lateral_while_pins_active_mm=max(z[z[:,8]>0,17],default=0.),max_tilt_while_pins_active_deg=math.degrees(max(z[z[:,8]>0,18],default=0.)),
        forward_ramps=fwd,forward_low=low(np.searchsorted(t,.19),stop,.05,10,True),loaded_rear=ramps,after_thread=fresh,unwind_low=lows,
        lip_return=dict(time_s=t[neg],angle_deg=back[neg],D_mm=z[neg,1],force_N=z[neg,95],applied_Nm=z[neg,5],detent_N=z[neg,11]),
        low_sensitivity=sensitivities,preload_window=zone,
        numerical=dict(moment_projected_max_error_Nm=max(abs(balance)),max_cam_J_error=max(z[:,69]),pressure_last_miss_N=max(z[:,29]),metal_error_N=max(z[:,30]),thrust_error_N=max(z[:,42]),
             opened_metal_N=max(z[:,31]),opened_thrust_N=max(z[:,43]),friction_excess_N=max(np.max(z[:,33]),np.max(z[:,44])),peak_angular_linearization_mm=max(z[:,70]),
             deposited_energy_increments_mJ=1000.*np.maximum(0.,z[:,76]).sum(),bearing_net_work_mJ=1000.*z[:,75].sum(),bearing_change_U_mJ=1000.*z[:,73].sum(),
             bearing_work_and_storage_mJ=1000.*z[:,76].sum(),worst_positive_step_mJ=1000.*np.max(z[:,76]),thread_friction_work_mJ=1000.*z[:,34].sum(),positive_thread_increments_mJ=1000.*z[:,35].sum(),
             peak_shield_radial_residual_N=max(z[:,91]),peak_pin_radial_residual_N=max(z[:,93]),max_unloaded_cells=int(max(z[:,60])),max_abs_lead_angle_rad=max(abs(z[:,68]))))
def check(k,hz,dest):
    base=V/'三维'/(k+'_'+str(hz));p=base.with_suffix('.npz');meta=read(base.with_suffix('.json'))
    z=np.load(p,allow_pickle=False);a=z['trace']
    assert z['channels'].shape==(108,)and a.shape==(meta['steps'],108)
    assert sha(root/'装配'/k/'model_provenance.json')==meta['model_source']
    assert hashlib.sha256(a.tobytes()).hexdigest()==meta['trajectory_sha256']
    for file,w in meta['source'].items():assert archived(root/file,w),file
    assert hashlib.sha256(z['waveform'].tobytes()).hexdigest()==meta['nominal_schedule_sha256']
    assert not meta['warnings'] and np.isfinite(a).all()
    assert np.max(abs(a[:,0]-(np.arange(len(a))+1)/hz))<1.e-8
    assert np.array_equal(a[:,21],a[:,24])and np.array_equal(a[:,21],a[:,25])
    assert min(np.min(a[:,j])for j in [6,7,11,12,13,14,15,27,40,41])>=-1.e-8
    s=summarize(a,hz,float(z['start_s']))
    num=s['numerical'];s['key']=k
    s['baseline']=meta['nominal_schedule_sha256']
    s['record']=sha(p);s['code']=sha(Path(__file__))
    s['held']=bool(s['min_hold_shoulder_N']>0 and s['min_hold_thread_N']>0 and s['min_hold_pairs']==(128 if k=='C'else 0)and s['max_hold_drive_Nm']==0)
    s['exited']=bool(s['final_depth_mm']<=0. and s['final_sleeve_mm']<=0. and not s['final_thread_N'] and not s['final_pairs'])
    assert s['held']==meta['hold_observed'] and s['exited']==meta['withdrawn']
    assert num['max_cam_J_error']<1.e-8 and num['moment_projected_max_error_Nm']<1.e-5
    assert max(num['metal_error_N'],num['thrust_error_N'])<1.e-3
    assert num['friction_excess_N']<1.e-6 and max(num['opened_metal_N'],num['opened_thrust_N'])<1.e-6
    assert num['bearing_work_and_storage_mJ']<1.e-5 and num['thread_friction_work_mJ']<0
    assert abs(s['preseat_Nm']-meta['preseat_peak_Nm'])<1.e-12
    assert abs(a[:,94]+a[:,95]-a[:,50]).max()<1.e-6
    caps=[]
    if hz==7680:
        for u in (['150','参考']if k=='C'else['150']):
            f=V/'限扭'/(k+'_'+u)
            c=read(f.with_suffix('.json'));arr=np.load(f.with_suffix('.npz'))['trace'];orig=a[4*hz:4*hz+len(arr)];diff=np.flatnonzero((arr!=orig).any(1))
            assert sha(V/'限扭'/(k+'_4秒.npz'))==c['initial_sha'] and sha(root/'检验/短段限扭.py')==c['source_sha']
            assert hashlib.sha256(arr.tobytes()).hexdigest()==c['trace_sha']
            cut=int(diff[0]);assert np.array_equal(arr[:cut],orig[:cut]) and np.max(a[:hz*4,5])<c['cap_Nm']
            assert orig[cut,5]>c['cap_Nm'] and arr[cut,5]==c['cap_Nm'] and max(arr[:,5])<=c['cap_Nm']
            hold=(arr[:,0]>=4.854)&(arr[:,0]<=5.084)
            assert hold.sum()==c['hold_n'] and max(abs(arr[hold,5]))==0.
            assert min(arr[hold,7])==c['min_stop_N']
            caps.append(dict(case=k,cap_Nm=c['cap_Nm'],cut_step=cut,cut_s=arr[cut,0],hold_steps=c['hold_n'],max_mm=max(arr[:,1]),min_hold_seat_N=c['min_stop_N'],min_hold_threads_N=c['min_thread_N'],min_hold_pairs=int(c['min_pairs']),held=c['held'],start=c['initial_sha']))
        if k=='C':assert caps[0]['start']==caps[1]['start']
    s['limits']=caps
    dest.mkdir(exist_ok=True,parents=True)
    dump(dest/(base.name+'_读数.json'),s)
    print(k,hz,s['held'],s['exited'],s['preseat_Nm'],[round(w['from_deg'],3)for w in s['loaded_rear']],[(round(w['angle_deg'],2),round(w['duration_ms'],2))for w in s['unwind_low']],flush=True)
    return s
def gather(out):
    nums=[check(k,hz,out)for k,hz in [('A',3840),('A',7680),('A',15360),('B',7680),('C',7680)]]
    assert len({r['baseline']for r in nums})==1
    csvout(out/'同起点限扭.csv',[p for r in nums for p in r['limits']])
    csvout(out/'三维整圈.csv',[{k:a for k,a in r.items()if isinstance(a,(int,float,str,bool))}for r in nums])
    csvout(out/'末段传矩.csv',[dict(key=r['key'],hz=r['hz'],**r['preload_window'])for r in nums])
    csvout(out/'三维数值复核.csv',[dict(key=r['key'],hz=r['hz'],**r['numerical'])for r in nums])
    csvout(out/'三维后坡.csv',[dict(key=r['key'],hz=r['hz'],**p)for r in nums for p in r['loaded_rear']])
    csvout(out/'近停计数.csv',[dict(key=r['key'],hz=r['hz'],**p)for r in nums for p in r['low_sensitivity']])
if __name__=='__main__':
 if not __debug__:raise RuntimeError('need assertions')
 p=argparse.ArgumentParser();p.add_argument('--dest',type=Path,required=True);p.add_argument('--case',choices=list('ABC'));p.add_argument('--hz',type=int,default=7680)
 a=p.parse_args()
 if a.case:check(a.case,a.hz,a.dest)
 else:gather(a.dest)
