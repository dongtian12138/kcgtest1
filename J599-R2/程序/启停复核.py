"""Same initial pose and drive on each direction. Keep actual stall/overrun distinct from command rate.
Sample sensitivity is swept. No direction-dependent friction, speed or stiffness.
"""
from j599.dynamics import *
from 整圈台架 import csvfile
from dataclasses import replace
out=data.parent/'验证/力学/方向性';out.mkdir(exist_ok=True,parents=True)
def probe(cfg,sign,rate,stiffness,brake,sub=64,sec=.0005):
    centre=12.35
    theta=(centre-(G.intervals(0)[1][1]+G.backlash/2))/h
    pitch=2*np.pi/cfg.teeth
    cfg=replace(cfg,phase=cfg.phase-(cfg.phase+theta)%pitch)
    # Assembled state. Evaluate the same first 10 drive periods in each direction.
    t=np.arange(round((.065+10.*pitch/rate)/sec)+1)*sec
    p=np.zeros((len(t),7));p[:,3]=stiffness;p[:,5]=brake
    p[:,4]=theta+sign*np.clip((t-.04)*rate,0.,10.*pitch)
    r=run(p,cfg,interval=sec,substeps=sub,q0=initial(cfg,centre,theta))
    # Count only the eight central command periods. Integrate actual displacement.
    hits=(r.t>=.04+1.8*pitch/rate)&(r.t<.04+9.8*pitch/rate)
    a=sign*(r.theta[hits]-theta);v=sign*r.omega[hits];D=r.D[hits];x=r.setback[hits]
    if np.min(r.D)<10.90 or np.max(r.D)>14.18:raise ValueError('outside middle stroke')
    moments=r.drive[hits]*sign
    diff=np.diff(a)
    q=dict(case=cfg.build,direction='tighten'if sign>0 else'loosen',command_rad_s=rate,drive_k_Nmm_rad=stiffness,
      brake_Nmms_rad=brake,Hz=round(1./(sec/sub)),sample_Hz=round(1/sec),
      actual_net_periods=np.ptp([a[-1],a[0]])/pitch,body_travel_mm=(D[-1]-D[0])*sign,
      relative_play_change_mm=(x[-1]-x[0])*sign,actual_mean_rad_s=np.mean(v),negative_fraction=(v<0.).mean(),
      speed_ratio_5=np.percentile(v,5)/rate,speed_ratio_95=np.percentile(v,95)/rate,
      torque_ripple_Nmm=np.ptp(np.percentile(moments,[5,95])),torque_mean_Nmm=moments.mean())
    for k in (.02,.05,.10):
        near=(abs(v)<k*rate)
        transitions=np.diff(np.r_[False,near,False].astype(int))
        lengths=(np.flatnonzero(transitions==-1)-np.flatnonzero(transitions==1))*sec
        tag=str(round(100*k))
        q['slow_fraction_'+tag]=near.mean()
        q['longest_ms_'+tag]=1000.*max(lengths,default=0.)
        q['stops_2ms_'+tag]=int((lengths>=.002).sum())
        q['stops_10ms_'+tag]=int((lengths>=.010).sum())
    return q
def main():
    rows=[]
    for tag in ('A','C'):
        c=Setup.for_build(tag)
        for K in [1200.,3500.,7000.]:
            for rate in [.4,.8,1.55,2.4]:
                for b in (5.,10.,30.):
                    for sign in (1,-1):
                        r=probe(c,sign,rate,K,b)
                        rows.append(r)
                    if b==10.:print(tag,K,rate,[(round(k['longest_ms_5'],2),k['stops_10ms_5'],round(k['slow_fraction_5'],3))for k in rows[-2:]],flush=True)
        csvfile(out/'中段速度.csv',rows)
    z=[]
    for k in (3500.,7000.):
        for sub in (16,32,64,128,256,512):
            for side in [1,-1]:z.append(probe(Setup(),side,1.55,k,10.,sub))
    csvfile(out/'中段时间步.csv',z)
if __name__=='__main__':main()
