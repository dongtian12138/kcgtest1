from 刚性 import *
t,p=experiment(3.)
r=[]
for n in (24,32,48,64,96,128):
 try:
    z=run(p[:3601],substeps=n)
    v=np.flatnonzero(z.normal_seat>0.)[0];j=int(v)
    k=dict(substeps=n,hz=1000*n,first_at_s=z.t[j],driver_at_first_Nmm=z.drive[j],max_seat_N=z.peak_seat.max(),hold_seat_N=np.mean(z.normal_seat[-100:]),
           max_overlap_seat_um=z.overlap_um_seat.max(),hold_torque_Nmm=z.drive[-1],last_depth_mm=z.D[-1])
 except Exception as e:k=dict(substeps=n,error=str(e))
 r.append(k);print(k,flush=True)
 open(data.parent/'验证/力学/对照/冗余刚性约束.json','w').write(json.dumps(r,indent=2))
