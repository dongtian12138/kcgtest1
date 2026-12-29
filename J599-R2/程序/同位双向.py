"""Matched middle-stroke trials and geometry reversals. Change no load by direction."""
from j599.dynamics import *
from 整圈台架 import csvfile
from dataclasses import replace
out=data.parent/'验证/力学/方向性';out.mkdir(exist_ok=True)
def probe(cfg,side,torque=None,steps=128,omega=1.55,K=3500.,brake=10.,sample=.0005,trace=None):
    # Start in the middle of flank clearance, in one of the valleys.
    centre=12.35
    theta=(centre-(G.intervals(0)[1][1]+G.backlash/2))/h
    phase=(cfg.phase+theta)%(2*np.pi/cfg.teeth)
    opts=replace(cfg,phase=cfg.phase-phase)
    q=initial(opts,centre,theta)
    mm=2*np.pi/opts.teeth
    n=min(10,int(.94/mm))
    T=mm*n/omega if torque is None else .16
    t=np.arange(round((T+.065)/sample)+1)*sample
    p=np.zeros((len(t),7));p[:,5]=brake
    if torque is None:
        p[:,3]=K;p[:,4]=theta+side*omega*np.clip(t-.04,0.,T)
    else:
        p[:,2]=side*torque*np.clip((t-.04)/.025,0.,1.)
    r=run(p,opts,interval=sample,substeps=steps,q0=q)
    phase=side*(r.theta-theta)/mm
    ix=(r.t>=.04+2.*mm/omega)&(r.t<=.04+T-.15*mm/omega) if torque is None else (r.t>=.07)
    # Require the fixture to stay in the usable middle stroke for quantitative comparisons.
    drive=side*r.drive[ix];raw=phase[ix]
    if torque is None:
        assert np.min(r.D)>10.90 and np.max(r.D)<14.18,(np.min(r.D),np.max(r.D))
    if trace is not None:
        np.savetxt(out/trace,np.c_[r.t,r.D,r.theta,phase,side*r.drive,side*r.omega,r.moment_cam,r.wave,r.setback,r.compression],
         delimiter=',',header='time_s,D_mm,angle_rad,travel_in_tooth_periods,effort_Nmm,speed_rad_s,cam_Nmm,wave_N,setback_mm,more_compression_mm',comments='',fmt='%.9g')
    return dict(direction='tighten' if side==1 else 'loosen',prescribed_Nmm=torque or 0.,tooth_count=cfg.teeth,cam_height_mm=cfg.height,
       broad_fraction=cfg.broad,mu_cam=cfg.mu_cam,mu_thread=cfg.mu_thread,pre_mm=cfg.pre,
       drive_stiffness_Nmm_rad=K,drive_damping_Nmm_s_rad=brake,rate_rad_s=omega,
       end_deg=np.degrees(side*(r.theta[-1]-theta)),end_travel_teeth=phase[-1],max_travel_teeth=phase.max(),
       min_D_mm=r.D.min(),max_D_mm=r.D.max(),mean_Nmm=drive.mean(),max_Nmm=drive.max(),p95_p05_Nmm=np.ptp(np.percentile(drive,[5,95])),std_Nmm=drive.std(),
       speed_max_rad_s=(side*r.omega[ix]).max(),speed_min_rad_s=(side*r.omega[ix]).min(),contact_peak_N=r.peak_cam[ix].max())
def main():
    controls=[]
    for name,cfg in [('default',Setup()),('flat',Setup(height=0.)),('symmetric',Setup(broad=.5)),('reverse',Setup(broad=.21))]:
        for sign in [1,-1]:
            z=probe(cfg,sign,trace=f"{name}_{'fwd'if sign>0 else'rev'}.csv")
            controls.append({'case':name,**z})
            print(name,sign,*np.round([z[k]for k in ('mean_Nmm','max_Nmm','p95_p05_Nmm','std_Nmm','end_travel_teeth')],4),flush=True)
    csvfile(out/'齿形替换.csv',controls)
    effort=[]
    for T in [100,130,150,170,190,210,230,250,280,300]:
        for s in [1,-1]:
            u=probe(Setup(),s,torque=T,brake=20.)
            effort.append(u)
        print('Nmm',T,'teeth',np.round([e['end_travel_teeth']for e in effort[-2:]],3))
    csvfile(out/'同力矩.csv',effort)
    tests=[]
    for variant in 'ABC':
        for direction in [1,-1]:
            p=probe(Setup.for_build(variant),direction,trace=f"{variant}_{'fwd'if direction>0 else'rev'}.csv")
            tests.append(dict(variant=variant,**p))
        print('ripple',variant,tests[-2]['p95_p05_Nmm'],tests[-1]['p95_p05_Nmm'],flush=True)
    csvfile(out/'配置同程.csv',tests)
if __name__=='__main__':main()
