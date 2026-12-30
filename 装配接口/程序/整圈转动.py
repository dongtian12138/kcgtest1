"""Independent full release in the production mesh solver. Retain aborted runs.
The actuator is a finite torsional spring and axial dashpot. Only the force input
is interpolated. There is no core translation, spin or contact history imposed.
"""
from 同轴转动 import Model,build,bench,sha,read,home,mj,np,ct,sys,os,Path,import_module,argparse,json
import hashlib,time,csv
sample=home.parent/'J599-S3'
sys.path.insert(0,str(sample/'程序'))
from 整程核验 import plan,bouts,dump
def run(folder,hzs,dest,axial=False,rate=1.55,damping=30.,k=3500.,travel=6.95,force=3.,start=7.1):
    meta=read(folder/'model_provenance.json');z=Model.from_build(meta);key=z.variant
    if not (z.te or z.sample):raise ValueError('Use S3 or TE')
    if meta['source_nq']==30:
        # Pull this jig's live mechanical code and geometry from precisely
        # the registered build, leaving only the arm and cable off the jig.
        assert meta['registered_L']['unmodified_128_pair_check']
        assert not axial and not ('refined_digits'in meta or 'rib_intersection'in meta)
        group='L定版'if meta.get('prestep_axial')else('L修正'if meta.get('axial_bearing')else'L整程')
        expected=read(home/'验证'/group/'编号'/(key+'.json'))['model_sha']
        assert sha(folder/'model_provenance.json')==expected
    elif not (meta['source_nq']==24 and meta['control_unchanged']):
        raise ValueError('unsupported origin')
    sys.path.insert(0,str(z.model))
    D=import_module(('te38999' if z.te else 'j599')+'.dynamics')
    T,t,u=plan(rate,k,damping,travel,force)
    if not np.isclose(D.start_angle(),u[0,4],atol=1.e-10,rtol=0.):raise ValueError('thread timing')
    assert D.G.signed(start,u[0,4])>0.
    fn=build(folder,axial,True);asset=folder/'finish/socket.bin'
    assert sha(asset)==meta['thread']['out_sha']
    dest.mkdir(exist_ok=True,parents=True)
    base=key+('_axis'if axial else '_free')
    for hz in hzs:
        m=bench(folder,axial);m.opt.timestep=1./hz;d=mj.MjData(m)
        d.qpos[-2:]=[z.half,D.start_angle()]
        d.qpos[0 if axial else 2]=-start
        mid=(np.arange(round(t[-1]*hz))+.5)/hz
        command=np.column_stack([np.interp(mid,t,row)for row in u.T])
        corrected='metal_sliding' in meta
        if corrected!=('define J35_RESOLVE_METAL' in (folder/'finish/plant.hpp').read_text()):
            raise ValueError('measurement width mismatch')
        a=np.zeros((len(mid),40 if corrected else 28));err=ct.create_string_buffer(256)
        alerts={}
        def collect(message):alerts[message]=alerts.get(message,0)+1
        previous=mj.get_mju_user_warning();mj.set_mju_user_warning(collect);ti=time.monotonic()
        try:count=fn(m._address,d._address,os.fsencode(asset),len(mid),command.ctypes.data,a.ctypes.data,err)
        finally:mj.set_mju_user_warning(previous)
        a=a[:count]
        if not np.isfinite(a).all():raise FloatingPointError('nonfinite record')
        assert np.array_equal(a[:,21],a[:,24])and np.array_equal(a[:,21],a[:,25])
        b=dest/f'{base}_{hz}'
        r=dict(version=meta['version'],model=key,hz=hz,dimensions=m.nv,rate_rad_s=rate,damping_Nms_rad=damping*.001,
          stiffness_Nm_rad=k*.001,travel_rad=travel,start_depth_mm=start,force_N=force,reverse_start_s=T+.77,steps=count,
          error=err.value.decode(),source_sha=sha(folder/'model_provenance.json'),law_sha=meta['law']['sha256'],
          mesh_sha=sha(asset),input_sha256=hashlib.sha256(u.tobytes()).hexdigest(),record_sha=hashlib.sha256(a.tobytes()).hexdigest(),
          alerts=alerts,cycle_ok=False,stop_time=d.time,last_state=d.qpos.tolist())
        if meta['source_nq']==30:
            r['source_nq']=30
            r['source_case']='registered L isolated connector'
            r['isolated']=True
            r['mechanics']={f:sha(folder/f)for f in ('finish/plant.hpp','physics/coupling.hpp','physics/mate_tables.hpp','finish/insert_load.hpp','finish/socket.bin','data/grasp.xml')}
            r['probe']={x:sha(home/'程序'/x)for x in ('同轴转动.py','同轴转动.cpp','整圈转动.py')}
        if count:
            hold=(a[:,0]>=T+.37)&(a[:,0]<=T+.60)
            holdOK=hold.any() and a[-1,0]>T+.60
            last=np.flatnonzero(a[:,1]-a[:,2]>=D.G.xy[:,1].min())
            bound=int(last[-1])+1 if len(last) else 0
            tstart=round(.19*hz);tback=round((T+.77)*hz);tcut=round((T+.19)*hz)
            loaded=np.flatnonzero(a[:,7]>0.)
            forceN=a[:,6];n=round(.005*hz);avg=np.r_[0.,np.cumsum(forceN)]
            r.update(peak_thread_sum_N=float(a[:,6].max()),max_thread_average_5ms_N=float(max(avg[n:]-avg[:-n])/n)if count>=n else None,
                     max_shoulder_N=float(a[:,7].max()),max_tilt_deg=float(np.rad2deg(a[:,18].max())),max_lateral_mm=float(a[:,17].max()),
                     interference_um=float(max(0.,-1000*a[:,9].min())),first_shoulder_s=float(a[loaded[0],0])if len(loaded) else None,
                     guide_peak_N=float(a[:,19].max()),bore_peak_N=float(a[:,27].max()),max_pairs=int(a[:,8].max()),
                     min_z_mm=float(a[:,2].min()),max_z_mm=float(a[:,2].max()),D_max_mm=float(a[:,1].max()),D_final_mm=float(a[-1,1]),
                     hold_min_shoulder_N=float(a[hold,7].min()) if holdOK else None,hold_drift_um=float(1000*np.ptp(a[hold,1])) if holdOK else None,
                     hold_pairs=int(a[hold,8].min())if holdOK else None,hold_abs_Nm=float(abs(a[hold,5]).max())if holdOK else None,
                     fill_steps=int(sum(a[:,22]>0.)),intersection_steps=int(sum(a[:,21]>0.)),sheet_steps=int(sum(a[:,23]>0.)),
                     max_loaded_steps=int(sum(a[:,8]==128)),end_clear=bool(a[-1,1]<=0. and a[-1,1]-a[-1,2]<=0.))
            r['cycle_ok']=bool(not alerts and not r['error'] and holdOK and r['hold_min_shoulder_N']>0. and
                   r['hold_pairs']==z.npairs and r['hold_abs_Nm']==0. and r['end_clear'] and a[-1,8]==0.)
            if count>tback and r['end_clear']:
                assert 0<bound<count
                r['last_possible_thread_s']=float(a[bound-1,0])
                r['mesh_free_by_s']=float(a[bound,0])
                w=a[:,[4,3,5]].copy();w[:,2]*=1000
                r['contact_to_clear_deg']=float(np.degrees(w[tback-1,1]-w[bound-1,1]))
                for sign,first,last,free,side in [(1,tstart,tcut,tcut,'tighten'),(-1,tback,count,bound,'loosen')]:
                    events=bouts(w,.05,10,hz,rate,sign,first,last,free)
                    inter=[e for e in events if e['kind']=='行程中']
                    # Preserve the timing-only count. Also distinguish contact
                    # with an already seated shoulder from an in-travel stall.
                    stops=0
                    if sign>0:
                        for e in inter:
                            i=round(e['start_s']*hz);j=round(e['end_s']*hz)
                            e['loaded_at_start']=bool(a[i,7]>0.)
                            e['min_stop_N']=float(a[i:j,7].min())
                            stops+=int(e['min_stop_N']>0.)
                    r[side]=dict(events=events,n=len(inter),on_stop=stops,in_travel=len(inter)-stops,travel_deg=float(np.degrees(sign*(w[last-1,1]-w[first-1,1]))),
                        delta_deg=np.diff([e['deg']for e in inter]).tolist(),
                        max_drive_Nm=float((sign*w[first:last,2]).max()*.001))
            if corrected:
                r['metal_sliding']=dict(source=meta['metal_sliding'],max_extra_solves=int(a[:,28].max()),
                    mean_extra_solves=float(a[:,28].mean()),peak_pressure_residual_N=float(a[:,30].max()),
                    mean_pressure_residual_N=float(a[:,30].mean()),L1_relative_error=float(a[:,30].sum()/max(1.e-30,(a[:,6]+a[:,7]).sum())),
                    max_pressure_across_gap_N=float(a[:,31].max()),total_across_gap_share=float(a[:,31].sum()/max(1.e-30,(a[:,6]+a[:,7]).sum())),
                    largest_gap_um=float(1000*a[:,32].max()),cone_excess_N=float(a[:,33].max()),friction_work_J=float(a[:,34].sum()),
                    positive_friction_J=float(a[:,35].sum()),last_delta_max_N=float(a[:,29].max()),max_error_time_s=float(a[a[:,30].argmax(),0]),
                    peak_solver_steps=int(a[:,36].max()),solver_limit=int(m.opt.iterations),peak_before_integration_N=float(a[:,37].max()),
                    peak_integration_difference_N=float(a[:,38].max()),peak_speed_difference_mm_s=float(a[:,39].max()))
            # A decimated view is for plotting only. Extrema and durations use every solved step.
            dec=np.unique(np.r_[np.arange(0,count,max(1,round(hz/200))),count-1,forceN.argmax(),a[:,9].argmin(),a[:,7].argmax()])
            if 'mesh_free_by_s'in r:dec=np.unique(np.r_[dec,bound-1,bound])
            if corrected:dec=np.unique(np.r_[dec,a[:,30].argmax(),a[:,31].argmax(),a[:,35].argmax()])
            np.savetxt(b.with_suffix('.csv'),a[dec],delimiter=',',fmt='%.10g',comments='',header='time_s,depth_mm,setback_mm,theta_rad,omega_rad_s,drive_Nm,thread_N,stop_N,pairs,gap_mm,thread_points,internal_N,bearing_N,seal_N,socket_N,EMI_N,yaw_rad,offset_mm,tilt_rad,guide_N,relative_angle_rad,intersections,filled,bisector,covered,projected,sleeve_axial_N,bore_N'+(',corrector_steps,last_update_N,pressure_error_N,open_load_N,max_positive_mm,cone_excess_N,friction_work_J,positive_work_J,solver_iterations,pressure_before_N,integration_delta_N,velocity_delta_mm_s'if corrected else ''))
        if 'force_balance'in meta:
            r.update(force_balance=meta['force_balance'],provenance=sha(folder/'model_provenance.json'))
            save=os.environ.get('J35_RIG_ARRAYS')
            if save:
                x=Path(save);x.mkdir(parents=True,exist_ok=True)
                assert hashlib.sha256(a.tobytes()).hexdigest()==r['record_sha']
                np.save(x/(b.name+'.npy'),a,allow_pickle=False)
        dump(b.with_suffix('.json'),r)
        print(base,hz,'time',round(d.time,3),'ok',r['cycle_ok'],r.get('hold_min_shoulder_N'),
              'dwell',[r.get(s,{}).get('n')for s in ('tighten','loosen')],r['error'],alerts,'cost',round(time.monotonic()-ti,1),flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('build',type=Path)
    ap.add_argument('--hz',type=int,nargs='+',default=[7680,15360,30720])
    ap.add_argument('--axis',action='store_true');ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--rate',type=float,default=1.55);ap.add_argument('--damping',type=float,default=30.)
    ap.add_argument('--stiffness',type=float,default=3500.);ap.add_argument('--travel',type=float,default=6.95)
    a=ap.parse_args()
    run(a.build.resolve(),a.hz,a.out.resolve(),a.axis,a.rate,a.damping,a.stiffness,a.travel)
