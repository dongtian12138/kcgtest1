"""From a free thread lead-in to metal contact, torque-off hold, reverse and free exit.
There is one passive contact model in both directions. No events, cuts or speed
profiles are supplied to the moving nut. The thresholds label data after integration.
"""
import numpy as np,sys,csv,json,hashlib,math,argparse,time
from pathlib import Path
from dataclasses import replace
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'模型'))
from j599.dynamics import Setup,Rig,initial,experiment,S,L,G,start_angle,columns,fields_input,config
folder=root/'验证/旋松'
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False,default=lambda o:o.item())+'\n')
def plan(rate=1.55,k=3500.,damping=30.,travel=6.95,force=3.,axial=.075):
    # Start from the existing full-cycle experiment and use a common angular speed.
    T=round(travel/rate,3)
    t,u=experiment(T,.001,k,damping,travel,force,axial)
    start=T+.77
    u[:,4]=np.where(t<.19+T,start_angle()+np.clip(rate*(t-.19),0.,travel),u[:,4])
    # Hold, uncouple the spring and re-grasp the unloaded ring with the same zero as R2.
    u[t>=start,4]=start_angle()+2*np.pi-np.clip((t[t>=start]-start)*rate,0.,2*np.pi+.32)
    return T,t,u
def moving_mean(y,w):
    acc=np.r_[0.,np.cumsum(y)]
    return (acc[w:]-acc[:-w])/w
def calc(cfg,hz,T,t,u):
    if hz%1000 or hz<1000:raise ValueError('whole integration ticks per millisecond required')
    sub=hz//1000
    rig=Rig(cfg,interval=1/hz,substeps=1)
    # Only the measured velocity, angle, and moment are needed at the native rate.
    # Keep all other channels at the millisecond cadence used in the 3-D viewer.
    y=np.empty(((len(t)-1)*sub,3))
    trend=np.empty((len(t)-1,len(columns)))
    done=0
    avg={'drive','wave','lip','seal','shield_muN','pin_normal','pin_elastic','pin_friction','pin_axial'}
    totals={'n_thread_rows','splits','input_work'}
    for j in range(0,len(t)-1,32):
        jj=min(j+32,len(t)-1);ns=jj-j
        z=np.linspace(0.,1.,sub,endpoint=False)[:,None]
        inputs=np.empty((ns*sub+1,7));inputs[-1]=u[jj]
        inputs[:-1].reshape(ns,sub,-1)[:]=(1.-z)*u[j:jj,None,:]+z*u[j+1:jj+1,None,:]
        r=rig.advance(inputs)
        if r.D.min()<=0:
            end=np.flatnonzero((r.D[sub-1::sub]<=0)&(r.D[sub-1::sub]-r.setback[sub-1::sub]<=0))
            if end.size:ns=int(end[0])+1;jj=j+ns;r=r[:ns*sub]
        y[j*sub:jj*sub,0]=r.omega;y[j*sub:jj*sub,1]=r.theta;y[j*sub:jj*sub,2]=r.drive
        for i,key in enumerate(columns):
            q=r[key].reshape(ns,sub)
            if key.startswith(('normal_','moment_')) or key in avg:x=q.mean(axis=1)
            elif key.startswith(('peak_','overlap_um_')) or key=='iterations':x=q.max(axis=1)
            elif key in totals:x=q.sum(axis=1)
            elif key=='thread_gap':x=q.min(axis=1)
            else:x=q[:,-1]
            trend[j:jj,i]=x
        done=jj
        if r.D[-1]<=0 and r.D[-1]-r.setback[-1]<=0:break
    trend[:done,0]=t[1:done+1]
    return np.rec.fromarrays(trend[:done].T,names=columns),y[:done*sub]
def bouts(raw,fraction,ms,hz,rate,sign,first,last,free):
    # first and last are drive or contact *boundaries*, not measured angles.
    w=raw[first:last];theta0=raw[first-1,1]
    slow=np.abs(w[:,0])<rate*fraction
    edges=np.diff(np.r_[False,slow,False].astype('i1'))
    starts=np.flatnonzero(edges>0);ends=np.flatnonzero(edges<0)
    qualified=1000*(ends-starts)>=ms*hz
    events=[]
    for a,b in zip(starts[qualified],ends[qualified]):
        v=w[a:b]
        kind=('起动'if a==0 else '终段' if b==len(w) else '脱牙后' if first+a>=free else '行程中')
        events.append(dict(kind=kind,start_s=float(first+a)/hz,end_s=float(first+b)/hz,
            duration_ms=1000.*(b-a)/hz,deg=float(np.degrees(sign*(v[0,1]-theta0))),
            deg_end=float(np.degrees(sign*(v[-1,1]-theta0))),peak_Nm=float((sign*v[:,2]).max()/1000)))
    return events
def run(code,which='S3',hz=128000,rate=1.55,k=3500.,damping=30.,travel=6.95,phase=0.,force=3.,output=None,
        full=False,axial=.075,**changes):
    cfg=Setup.for_build(code,phase=math.radians(phase),**changes)
    # All ablations use the SAME external motion and release conditions.
    # The outer thread is never changed. Only the hidden relative cam changes.
    if which=='dense':cfg=replace(cfg,teeth=68,broad=.79)
    elif which=='flat':cfg=replace(cfg,height=0.)
    elif which=='mirror':cfg=replace(cfg,broad=1.-cfg.broad)
    elif which=='symmetric':cfg=replace(cfg,broad=.5)
    elif which!='S3':raise ValueError(which)
    T,t,u=plan(rate,k,damping,travel,force,axial)
    tic=time.monotonic();r,w=calc(cfg,hz,T,t,u)
    sub=hz//1000
    hold=(r.t>=T+.37)&(r.t<=T+.60)
    tstart=int(round(.19*hz));tback=int(round((T+.77)*hz));tcut=round((T+.19)*hz)
    seated=np.flatnonzero(r.normal_seat>0)
    release=r.D-r.setback<G.xy[:,1].min()
    bound=(1+np.flatnonzero(~release)[-1])*sub if (~release).any()else 0
    # This bound means ALL angular positions are clear of both thread starts.
    # Last loaded contact and physical rim separation are reported separately.
    last_load=np.flatnonzero(r.normal_thread>0)
    last_load_ms=1+int(last_load[-1])if len(last_load)else 0
    result=dict(version=config['version'],profile=which,case=code,rate_rad_s=rate,drive_k_Nm_rad=k*.001,damping_Nms_rad=damping*.001,
        drive_excursion_rad=travel,axial_N=force,axial_damping_Ns_mm=axial,phase_deg=phase,
        settings=changes,hz=hz,steps=len(w),input_sha256=hashlib.sha256(u.tobytes()).hexdigest(),
        post_step_omega_angle_drive_sha256=hashlib.sha256(w.data).hexdigest(),
        first_turn_s=.19,first_contact_shoulder_s=float(r.t[seated[0]])if len(seated)else None,reverse_start_s=T+.77,
        first_held_mm=float(r.D[hold][0]),hold_min_shoulder_N=float(r.normal_seat[hold].min()),
        hold_drift_um=float(np.ptp(r.D[hold])*1000),hold_moment_Nm=float(np.max(abs(r.drive[hold]))*.001),
        hold_pairs=int(r.pin_pairs[hold].min()),last_pairs=int(r.pin_pairs[-1]),D_final_mm=float(r.D[-1]),
        end_s=float(r.t[-1]),mesh_free_by_s=float(bound/hz),last_loaded_mesh_s=last_load_ms*.001,
        end_clear=bool(r.D[-1]<=0 and r.D[-1]-r.setback[-1]<=0),deepest_mm=float(r.D.max()),
        highest_drive_Nm=float(r.peak_drive.max()*.001),min_z_slack_mm=float(r.setback.min()),max_z_slack_mm=float(r.setback.max()),
        phase_samples=int(cfg.teeth),rise_mm=cfg.height,forward_share=cfg.broad,
        numerical_overlap_um={a:float(r['overlap_um_'+a].max())for a in ['cam','thread','seat','front','back']},
        extra_bisections=int(r.splits.sum()),peak_iter=int(r.iterations.max()),states_finite=bool(np.isfinite(w).all()))
    if tback>=len(w):raise ValueError('no unloading stroke')
    result['contact_to_clear_deg']=float(np.degrees(w[tback-1,1]-w[bound-1,1])) if bound>tback else None
    result['angle_to_exit_deg']=float(np.degrees(w[tback-1,1]-w[-1,1]))
    result['angle_to_last_load_deg']=float(np.degrees(w[tback-1,1]-w[last_load_ms*sub-1,1])) if last_load_ms*sub>tback else None
    result['cycle_ok']=bool(result['states_finite']and result['hold_min_shoulder_N']>0 and result['hold_moment_Nm']==0 and
                        result['hold_pairs']==(128 if code=='C'else 0) and result['last_pairs']==0 and result['end_clear'])
    sensitivity=[]
    for sign,first,last,free,side in [(1,tstart,tcut,tcut,'tighten'),(-1,tback,len(w),bound,'loosen')]:
        def scores(fraction,ms):
            return bouts(w,fraction,ms,hz,rate,sign,first,last,free)
        events=scores(.05,10)
        inter=[e for e in events if e['kind']=='行程中']
        result[side]=dict(events=events,n=len(inter),travel_deg=float(np.degrees(sign*(w[last-1,1]-w[first-1,1]))),
                         delta_deg=np.diff([e['deg']for e in inter]).tolist(),
                         max_drive_Nm=float((sign*w[first:last,2]).max()*.001))
        # Vary both thresholds without feeding them into the mechanical model.
        for f in (.025,.05,.10):
            ev=scores(f,0)
            for ms in (5,10,15):
                sensitivity.append(dict(side=side,fraction=f,ms=ms,
                   n=sum(e['kind']=='行程中'and e['duration_ms']>=ms for e in ev)))
    result['threshold_check']=sensitivity
    if output:
        output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
        if full:
            a=np.column_stack([r[k]for k in columns]+[u[1:len(r)+1,i]for i in range(7)])
            np.savetxt(output.with_suffix('.csv'),a,delimiter=',',header=','.join(columns+fields_input),comments='',fmt='%.11g')
            result['recorder_sha256']=sha(output.with_suffix('.csv'))
        dump(output.with_suffix('.json'),result)
    print(code,which,hz,rate,phase,'hold',round(result['hold_min_shoulder_N'],3),'ok',result['cycle_ok'],
          'dwell',result['tighten']['n'],result['loosen']['n'],
          [round(a['deg'],2)for a in result['loosen']['events']if a['kind']=='行程中'][:6],round(time.monotonic()-tic,2),flush=True)
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--hz',type=int,default=128000)
    p.add_argument('--model',choices=list('ABC'),default='A');p.add_argument('--out',type=Path)
    p.add_argument('--profile',default='S3');p.add_argument('--rate',type=float,default=1.55)
    p.add_argument('--full',action='store_true');p.add_argument('--phase',type=float,default=0.)
    u=p.parse_args()
    run(u.model,u.profile,u.hz,u.rate,phase=u.phase,full=u.full,output=u.out or folder/f'{u.model}_{u.profile}_{u.hz}')
