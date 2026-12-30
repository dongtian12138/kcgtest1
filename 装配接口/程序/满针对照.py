"""Unloading control: identical nut position and relative angle, known direction.
Change only metal clip friction or how much axial travel is initially left.
Neither knob motion nor axial feed is prescribed. The full turn remains the primary result.
"""
from 整圈转动 import *
import tempfile
def examine(asset,dest,hzs,positions,axis):
    meta=read(asset/'model_provenance.json')
    assert meta['metal_pairs']==128 and meta['target']=='C' and 'metal_sliding'in meta
    model=Model.from_build(meta)
    sys.path.insert(0,str(model.model));D=import_module('j599.dynamics')
    config=meta['law']['material'];mu=config['mu_pin']
    assert mu in (0.,.25) and meta['metal_sliding']['corrector_iterations']==64
    src=asset/'finish/socket.bin';assert sha(src)==meta['thread']['out_sha']
    go=build(asset,axis,True)
    dest.mkdir(exist_ok=True,parents=True)
    phi=np.radians(12.)
    front=D.S['shoulder']+D.h*(phi-D.start_angle()-2*np.pi)+D.G.backlash-.001
    assert D.G.signed(front,phi)>0.
    for hz in hzs:
        t=(np.arange(round(.55*hz))+.5)/hz
        cmd=np.zeros((len(t),7));cmd[:,1]=-1.2;cmd[:,3]=3500.;cmd[:,4]=phi-1.55*np.maximum(t-.06,0.)
        cmd[:,5]=30.;cmd[:,6]=.075
        for x in positions:
            assert 0<=x<=1
            m=bench(asset,axis);m.opt.timestep=1/hz;d=mj.MjData(m)
            d.qpos[-2:]=[model.half-x,phi];d.qpos[0 if axis else 2]=-(front+x)
            output=np.zeros((len(t),40));err=ct.create_string_buffer(256)
            previous=mj.get_mju_user_warning();events={}
            def count(s):events[s]=events.get(s,0)+1
            mj.set_mju_user_warning(count)
            try:n=go(m._address,d._address,os.fsencode(src),len(t),cmd.ctypes.data,output.ctypes.data,err)
            finally:mj.set_mju_user_warning(previous)
            if n!=len(t) or err.value or events:raise RuntimeError(n,err.value,events)
            a=output
            assert np.isfinite(a).all() and np.all(a[:,7]==0.)
            # Full step labels relative to the *narrow flank*, separate
            # actual world heading from cam angle. Allow yaw of the keyed core.
            release=-np.degrees(a[:,20]);vel=a[:,4]
            test=(release>=-5.)&(release<=5.)
            spike=np.diff(np.r_[False,abs(vel)<1.55*.05,False].astype(int))
            pauses=[]
            for i,j in zip(np.where(spike==1)[0],np.where(spike==-1)[0]):
                if (j-i)*1000<10*hz:continue
                pauses.append(dict(start_s=i/hz,end_s=j/hz,duration_ms=1000*(j-i)/hz,in_window=bool(test[i]),
                  cam_angle_deg=float(release[i]),body_mm=float(a[i,1]),setback_mm=float(a[i,2]),
                  socket_pairs=int(a[i,8]),drive_Nm_max=float(-a[i:j,5].min()),thread_max_N=float(a[i:j,6].max())))
            within=[r for r in pauses if r['in_window']]
            info=dict(hz=hz,axial_fixture=axis,mu_pin=mu,x_initial_mm=x,thread_initial_mm=float(front),input_sha=hashlib.sha256(cmd.tobytes()).hexdigest(),
                geometry_sha=meta['thread']['out_sha'],config_sha=meta['law']['sha256'],data_sha=hashlib.sha256(a.tobytes()).hexdigest(),
                window_deg=[-5.,5.],start_deg=float(release[0]),end_deg=float(release[-1]),intervals=pauses,
                window_pauses=len(within),window_min_pairs=int(a[test,8].min()),window_min_setback_mm=float(a[test,2].min()),
                window_max_setback_mm=float(a[test,2].max()),window_max_drive_Nm=float(-a[test,5].min()),
                peak_overlap_um=float(-1000*a[:,9].min()),max_error_N=float(a[:,30].max()),bisector_steps=int((a[:,23]>0).sum()))
            key=f"{'axial'if axis else 'free'}_{hz}_{round(mu*100)}_{round(x*100)}"
            dump(dest/(key+'.json'),info)
            sel=np.unique(np.r_[np.arange(0,n,round(hz/1000)),n-1,(a[:,5]).argmin(),a[:,30].argmax()])
            np.savetxt(dest/(key+'.csv'),np.c_[a[:,0],release,a[:,[1,2,4,5,6,8,11,12,14,16,19,23,30]]][sel],delimiter=',',fmt='%.10g',comments='',
             header='t_s,cam_deg,body_mm,setback_mm,speed_rad_s,drive_Nm,thread_N,pairs,cam_N,thrust_N,clip_N,yaw_rad,keys_N,residual_faces,pressure_l1_N')
            print(key,n,round(release[-1],2),info['window_min_pairs'],[(round(e['cam_angle_deg'],3),round(e['duration_ms'],2))for e in within],flush=True)
            assert release[-1]>5. and a[0,8]==128
            # When extraction friction is removed the core can withdraw
            # sooner. Do not assume all contacts remain wet for the panel.
            if mu>0:assert info['window_min_pairs']==128
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('build',type=Path)
    p.add_argument('--out',type=Path,default=home/'验证/压力/第二处')
    p.add_argument('--positions',nargs='+',type=float,default=[1.,.25])
    p.add_argument('--hz',nargs='+',type=int,default=[15360,7680,30720])
    p.add_argument('--axis',action='store_true')
    a=p.parse_args();examine(a.build.resolve(),a.out,a.hz,a.positions,a.axis)
