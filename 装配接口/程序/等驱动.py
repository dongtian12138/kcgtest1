"""Identical spring handle histories for the two reconstructed mechanisms.
The envelope applies to this drive and initial condition only.
"""
from 双向慢转 import J,T,np,Path,root,csv
out=root/'验证/同驱动'
def test(key,sgn,depth,spring=3500.,damping=30.,hz=256000,rate=1.55,save=False):
    model=T if key=='TE'else J
    theta=(depth-(model.G.intervals(0)[1][1]+model.G.backlash*.5))/model.h
    if key=='TE':
        cfg=T.Setup(phase=-theta)
        q0=T.initial(depth,theta)
    else:
        cfg=J.Setup.for_build(key,phase=-(theta%(2*np.pi/68)))
        q0=J.initial(cfg,depth,theta)
    rig=model.Rig(cfg,q0=q0,substeps=1,interval=1./hz)
    angle=2*np.pi/68
    end=round(hz*(.05+10.*angle/rate))
    data=[]
    for n in range(0,end,4096):
        t=np.arange(n,min(n+4096,end)+1)/hz
        u=np.zeros((len(t),7))
        u[:,3]=spring;u[:,4]=theta+sgn*np.clip((t-.04)*rate,0.,10*angle);u[:,5]=damping
        r=rig.advance(u)
        data.append(np.c_[t[1:],sgn*(r.theta-theta),sgn*r.omega,sgn*r.drive*.001,r.D,r.setback,r.pin_pairs,r.normal_seat])
    a=np.vstack(data)
    w=a[(a[:,0]>=.04+1.8*angle/rate)&(a[:,0]<.04+9.8*angle/rate)]
    v=w[:,2];q=w[:,3]
    slow=abs(v)<.05*rate
    edges=np.diff(np.r_[False,slow,False].astype(int))
    dt=(np.where(edges<0)[0]-np.where(edges>0)[0])/hz
    label='tighten' if sgn>0 else 'loosen'
    if save:
        # Times and terminal values 0.25 ms apart. Preserve the extrema of angle speed.
        group=hz//4000; b=w[:len(w)//group*group].reshape(-1,group,w.shape[1])
        np.savetxt(out/f'{key}_{label}.csv',np.c_[b[:,-1,0:2],b[:,:,2].min(1),b[:,:,2].mean(1),b[:,:,2].max(1),b[:,:,3].mean(1),b[:,-1,4:]],
          delimiter=',',comments='',header='t,turn_rad,min_rad_s,mean_rad_s,max_rad_s,drive_Nm,body_mm,play_mm,pairs,seat_N',fmt='%.10g')
    assert abs(w[:,7]).max()==0
    return dict(model=key,side=label,initial_mm=depth,Hz=hz,stiffness_Nm_rad=spring*.001,damper_Nms_rad=damping*.001,
                speed_rad_s=rate,handle_deg=8.*360/68.,travel_deg=np.rad2deg(w[-1,1]-w[0,1]),min_rad_s=min(v),
                max_slow_ms=1000.*max(dt,default=0.),dwells_10ms=int(sum(dt>=.01)),slow_fraction=slow.mean(),
                mean_Nm=q.mean(),p95_p05_Nm=np.ptp(np.percentile(q,[5,95])),drive_peak_Nm=q.max(),min_pairs=w[:,6].min())
def main():
    out.mkdir(parents=True,exist_ok=True);rows=[]
    for k in ('A','B','C','TE'):
        for d in (12.35,13.62):
            for c in (10.,30.):
                for hz in (128000,512000,1024000):
                    for s in (1,-1):
                        item=test(k,s,d,damping=c,hz=hz,save=(d==12.35 and c==30. and hz==1024000))
                        rows.append(item)
                        if hz==1024000:print(k,d,c,s,item['dwells_10ms'],round(item['max_slow_ms'],3),round(item['p95_p05_Nm'],4),flush=True)
        with (out/'两款同驱动.csv').open('w',encoding='utf-8-sig')as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
if __name__=='__main__':main()
