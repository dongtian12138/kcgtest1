"""Read-only metering of torque, load centre, pins, bore, seal and contacts.
No field produced here is used by the online control procedure."""
from 进度 import *
from 受力全窗 import worst
def blocks(trial,meter=None,*,source_version=None):
    if source_version is None:source_version=trial.relative_to(D).parts[0]
    else:
        assert meter is None and trial.resolve()==trial and trial.parent.parent==Path('/dev/shm')
        assert trial.parent.name.startswith('closed-grips-')and trial.parent.stat().st_uid==os.getuid()
        assert spec(source_version)['model']=='S5-C'
    grip_half=half(source_version)
    pr=trial/'finish'if meter else trial;bp=pr/('trajectory.csv' if meter else 'trace.csv')
    g=meter or trial
    rows=lines(bp.with_suffix('.csv.forces'))
    full=raw(g/'2.f64',22);sh=raw(pr/('m2_steps.f64'if meter else 'thread.f64'),18)
    # The early per-process C stdio streams may still have a buffered tail.
    # Use the exact solver seam, and check final lengths when closed.
    h0=round(float(rows[0]['t0'])*1920)if meter and rows else 0
    if meter and (trial/'manifest.json').exists():
        assert h0==sum((g/f'{n}.f64').stat().st_size//176 for n in (0,1))
    xyz=raw(trial/'digits.f32.contact',30,4)[h0:]
    slip=raw(trial/'digits.f32.split',24,4)[h0:]
    forces=raw(trial/'digits.f32',24,4)[h0:]
    times=raw(bp.with_suffix('.csv.poses'),31)
    nc=min(len(p) for p in (xyz,slip,forces,times,full,sh));start=0;data=[]
    for r in rows:
        act=int(r['act']);num=int(r['index']);n=int(r['steps'])
        if num<0:continue
        u=start;v=start+n;start=v
        if v>nc or n<768 or act not in (6,5):continue
        k=max(u,1);a=full[k:v];b=sh[k:v]
        ring=a[:,[17,11,5]];total=a[:,[16,10,4]]
        q=xyz[k:v,:27].reshape(-1,3,9)[:,::-1].astype(float)
        y=slip[k:v].reshape(-1,3,8)[:,::-1].astype(float)
        assert abs(times[k-1:v-1,29]-full[k-1:v-1,2]).max()<1.e-9
        geom=-y[:,:,2];stick=-y[:,:,3];tq=.001*a[:,[20,14,8]]
        err=float(abs((geom+stick)-tq).max())
        assert err<2.e-6,(num,err)
        signed=tq.sum(1);sums=np.cumsum(np.r_[0.,signed]);avg=(sums[768:]-sums[:-768])/768
        t=int(avg.argmax());selected=slice(t,t+768)
        signed_per=tq[selected].mean(0)
        def contact(ix):
            ids=(ring[:,ix]>0.)&(total[:,ix]==ring[:,ix])
            w=ring[ids,ix]
            if not len(w):return None
            height=q[ids,ix,2]/w+times[k-1:v-1,29][ids]-grip_half
            order=height.argsort();ordw=np.cumsum(w[order]);norm=ordw[-1]
            center=height[order[np.searchsorted(ordw,np.array([.05,.50,.95])*norm)]]
            return dict(center_mm=center.tolist(),nominal_land_or_shoulder_fraction=float(w[(height>=7.54)&(height<16.28)].sum()/norm),
                single_face_steps=int(ids.sum()),integrated_slip_speed_mm=float((q[ids,ix,7]/w).sum()/7680))
        out=a[:,[19,13,7]]
        w=forces[k:v,3:6][:,::-1]
        body=float(r['depth1'])-float(r['depth0']);degree=math.degrees(float(r['spin1'])-float(r['spin0']))
        ring_mm=body+float(a[-1,2]-full[k-1,2])
        data.append(dict(index=num,mode=act,start=k,end=v,depth_mm=float(r['depth1']),advance_mm=body,
               relative_deg=degree,play0_mm=float(full[k-1,2]),play1_mm=float(a[-1,2]),ring_axis_approx_mm=ring_mm,
               min_pins=int(r['min_pins']),max_pins=int(r['max_pins']),min_stop=float(r['min_stop']),max_stop=float(r['max_stop']),
               hand_peak_N=out.max(0).tolist(),hand_100ms_N=[worst(x,100)[0]for x in out.T],over30_ms=float((out.max(1)>30).sum()/7.68),
               drive_peak_Nm=w.max(0).tolist(),drive_at_ceiling_ms=((w==np.float32(3.888)).sum(0)/7.68).tolist(),
               torque_window_begin=k+t,torque100_Nm=float(signed_per.sum()),per=signed_per.tolist(),normal=geom[selected].mean(0).tolist(),
               friction=stick[selected].mean(0).tolist(),motion_N=out[selected].mean(0).tolist(),
               fixture_samples=int((a[:,[21,15,9]]>0.).any(axis=1).sum()),error=err,
               contact_F123=[contact(i)for i in range(3)]))
    return data
def report(a,n=6):
    print('act   z_mm feed_mm spin_deg  n_pins   stopMax_N   peak_N   mean100_N   T100Nm   geom   fric   axial_locations')
    for q in a[-n:]:
        print('%d.%d %7.4f %+.4f %+.3f %3d %6.1f %5.2f %5.2f %5.3f %+.3f %+.3f'%(q['index'],q['mode'],q['depth_mm'],q['advance_mm'],
         q['relative_deg'],q['max_pins'],q['max_stop'],max(q['hand_peak_N']),max(q['hand_100ms_N']),q['torque100_Nm'],sum(q['normal']),sum(q['friction'])),
          [round(v['center_mm'][1],3)if v else None for v in q['contact_F123']])
def allruns(v,t,save=False):
    p,g,q=paths(v,t);a=blocks(p,g);report(a,8)
    if save:
        m=read(p/'manifest.json')
        extra={k:sha(p/k)for k in ('digits.f32','digits.f32.contact','digits.f32.split','finish/trajectory.csv.forces','finish/m2_steps.f64')}
        assert all(m[k]==h for k,h in extra.items())
        write(q/'接触分解.json',dict(case=t,experiment=v,scored=False,method=sha(Path(__file__)),records=a,
                 inputs=extra,stream=sha(g/'2.f64'),trial=sha(p/'manifest.json'),hz=7680,
                 note='F1,F2,F3. Contact axial centres are force-weighted projections when only the ring is held, not a face classification. Signed moments in one common window. Integrals of relative speed are not net spin.'))
if __name__=='__main__':assert __debug__;allruns(sys.argv[1],sys.argv[2],'save'in sys.argv)
