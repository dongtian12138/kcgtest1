"""Re-run exactly the same applied inputs as the rejected simultaneous rigid-contact comparison."""
from j599.dynamics import *
t,p=experiment(3.,axial_damper=0.)
results=[]
for n in (24,32,48,64,96,128,192,256):
    z=run(p[:3601],Setup(inner_support=False),substeps=n)
    v=np.flatnonzero(z.normal_seat>0.)[0];j=int(v)
    k=dict(substeps=n,hz=1000*n,first_at_s=z.t[j],driver_at_first_Nmm=z.drive[j],max_seat_N=z.peak_seat.max(),hold_seat_N=np.mean(z.normal_seat[-100:]),
           max_overlap_seat_um=z.overlap_um_seat.max(),hold_torque_Nmm=z.drive[-1],last_depth_mm=z.D[-1],peak_coupling_Nmm=z.peak_drive.max(),
           peak_gear_N=z.peak_cam.max(),max_cam_overlap_um=z.overlap_um_cam.max(),peak_thread_N=z.peak_thread.max())
    results.append(k);print(n,*np.round([k[q]for q in ('max_seat_N','hold_seat_N','peak_gear_N','max_cam_overlap_um','peak_thread_N')],5),flush=True)
    (data.parent/'验证/力学/对照/物理柔度约束.json').write_text(json.dumps(results,indent=2))
