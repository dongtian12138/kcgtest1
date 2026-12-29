"""Independent sample-rate test for the *motion* of the sleeve in opposite directions.
This is one identified example from a published sweep, never a human perceptual threshold.
"""
from j599.dynamics import *
from 整圈台架 import csvfile
from dataclasses import replace
out=data.parent/'验证/力学/方向性'
def experiment_side(sign,hz,damping=30.,rate=1.55,k=3500.,dump=False,teeth=L['count'],height=L['height'],broad=L['broad_fraction'],version='A',D=12.35,play=0.,flank=.5,register=None):
    pitch=2*np.pi/teeth
    theta=(D-play-(G.intervals(0)[1][1]+G.backlash*flank))/h
    cfg=Setup.for_build(version,teeth=teeth,phase=-(theta%pitch),height=height,broad=broad)
    # Same start in a tooth valley. Use a spring handle without specifying ring motion.
    q=initial(cfg,D,theta,play)
    rig=Rig(cfg,q,interval=1./hz,substeps=1)
    start=.04+1.8*pitch/rate;end=.04+9.8*pitch/rate
    stop=round(hz*(end+.01));parts=[]
    stride=4096
    for first in range(0,stop,stride):
        t=np.arange(first,min(first+stride,stop)+1)/hz
        u=np.zeros((len(t),7));u[:,3]=k;u[:,5]=damping;u[:,4]=theta+sign*np.clip((t-.04)*rate,0.,10.*pitch)
        r=rig.advance(u)
        parts.append(np.c_[t[1:],r.D,sign*(r.theta-theta),sign*r.omega,sign*r.drive,r.setback,r.compression,r.lip,r.normal_cam,r.pin_pairs,r.normal_seat])
    points=np.vstack(parts);w=points[(points[:,0]>=start)&(points[:,0]<end)]
    if register is None:
        assert np.max(np.abs(w[:,7]))<1.e-10
    else:
        register.update(start_mm=D,initial_setback_mm=play,initial_thread_fraction=flank,
            largest_lip_N=float(np.max(abs(w[:,7]))),min_pairs=int(w[:,9].min()),peak_seat_N=float(w[:,10].max()))
    v=w[:,3]
    rep=dict(version=version,side='tighten'if sign>0 else 'loosen',hz=hz,damping_Nmm_s_per_rad=damping,rate_rad_s=rate,k_Nmm_per_rad=k,
        n=len(w),teeth=teeth,depth_min_mm=w[:,1].min(),depth_max_mm=w[:,1].max(),
        net_periods=(w[-1,2]-w[0,2])/pitch,min_speed_rad_s=v.min(),max_speed_rad_s=v.max(),
        minimum_angle_step_rad=np.min(np.diff(w[:,2])),percent_nonforward=np.mean(v<=0)*100,
        p05_speed=np.percentile(v,5),p95_speed=np.percentile(v,95),moment_p95_p05_Nmm=np.ptp(np.percentile(w[:,4],[5,95])))
    code=(('近照_' if register is not None else '')+version+'_'+str(round(damping))+'_')
    for f in (.02,.05,.10):
        slow=abs(v)<f*rate;edge=np.diff(np.r_[False,slow,False].astype(int))
        ix,ex=np.flatnonzero(edge>0),np.flatnonzero(edge<0)
        dt=(ex-ix)/hz;id0=str(round(100*f))
        rep['slow_fraction_'+id0]=slow.mean();rep['max_ms_'+id0]=1000*max(dt,default=0.)
        rep['over_10ms_'+id0]=int(np.sum(dt>=.010))
        if dump and id0=='5':
            spans=[dict(first_s=w[a,0],last_s=w[b-1,0],ms=l*1.e3,position_periods=w[a,2]/pitch,depth_mm=w[a,1])for a,b,l in zip(ix,ex,dt)if l>=.002]
            if spans:csvfile(out/('近停段_'+code+rep['side']+'.csv'),spans)
    if dump:
        # Archive a 0.25 ms envelope. Keep all raw extrema in every packet.
        width=hz//4000
        b=w[:len(w)//width*width].reshape(-1,width,w.shape[1]);v=b[:,:,3]
        mat=np.c_[b[:,-1,0],b[:,-1,1],b[:,-1,2],v.min(1),v.mean(1),v.max(1),b[:,:,4].mean(1),b[:,-1,5],b[:,-1,6]]
        np.savetxt(out/('逐步_'+code+rep['side']+'.csv'),mat,delimiter=',',header='t,D_mm,travel_rad,min_rad_s,mean_rad_s,max_rad_s,mean_Nmm,setback_mm,compression_mm',fmt='%.11g',comments='')
    print(hz,damping,rep['side'],np.round([v.min(),rep['net_periods'],rep['slow_fraction_5'],rep['max_ms_5'],rep['over_10ms_5']],6),flush=True)
    return rep
if __name__=='__main__':
    items=[]
    for hz in (32000,64000,128000,256000,512000,1024000):
        for side in [1,-1]:
            items.append(experiment_side(side,hz,dump=hz==1024000))
    for case,damping in [('A',10.),('C',10.),('C',30.)]:
        for side in [1,-1]:items.append(experiment_side(side,1024000,version=case,damping=damping,dump=True))
    csvfile(out/'逐步速度检查.csv',items)
