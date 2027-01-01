"""A kinematic centre at zero depth does not prove the tilted plug cleared.
Keep raw 3840 Hz late recapture visible. Replay from 8.75s at fixed rates,
or extend the final command (no extra force or torque) after the saved end.
Restoring each file carries all integration, lip and sliding history.
"""
import numpy as np,sys,os,hashlib,argparse,json,csv
from pathlib import Path
from 连续台架 import root,sha,plan,names,mj,register,motion
def check(k,hz,out,common=False):
    for key in ('BENCH_MAX_CLOSING_NM','BENCH_KEEP_FREE','J35_BEARING_LOG','B4_M2_TRACE'):os.environ.pop(key,None)
    label=k+'_'+str(hz)
    if common:assert k=='A'
    src=root/'验证/退出/起点'/('A_3840_8.75.npz'if common else label+'_末.npz')
    z=np.load(src,allow_pickle=False);t0=float(z['t']);prefix=z['trace_ref']if common else None
    mdl,meta,m,d,fn=register(k,hz,False)
    assert sha(mdl/'model_provenance.json')==z['model_sha'].item()
    mj.mj_setState(m,d,z['state'],mj.mjtState.mjSTATE_INTEGRATION);mem=z['history'].copy()
    assert abs(t0-d.time)<1e-8
    T,t,u=plan()
    if common:
        assert abs(t0-8.75)<1e-8
        mid=(round(t0*hz)+np.arange(hz//2)+.5)/hz
        drive=np.column_stack([np.interp(mid,t,c)for c in u.T])
        key=label+'_同起点'
    else:
        # Continue the final level, not the prior angular target. No drive
        # spring or rotary brake. Applied force is -3 N plus the original damper.
        assert u[-1,0]==u[-1,2]==u[-1,3]==u[-1,5]==0. and u[-1,1]==-3.
        drive=np.tile(u[-1],(round(hz*.25),1))
        key=label+'_续拔'
    out.mkdir(exist_ok=True,parents=True)
    os.environ['BENCH_KEEP_FREE']='1'
    try:a=motion(mdl/'finish/socket.bin',m,d,fn,drive,hz//8,sys.stdout,history=mem,checkpoints=out/('.'+key))
    finally:os.environ.pop('BENCH_KEEP_FREE',None)
    assert len(a)==len(drive)
    if common and hz==3840:assert np.array_equal(a,prefix)
    assert max(a[:,29])<1e-5 and np.isfinite(a).all()
    assert np.array_equal(a[:,21],a[:,24]) and np.array_equal(a[:,24],a[:,25])
    # All points of the plug are within radius 24 mm and at a nonnegative
    # station. The cambered ring begins at s=1.5494. This conservative support
    # plane is independent of the colour bands or camera geometry.
    assert max(a[:,18])<np.pi/2 and min(a[:,2]+1.5494)>0.
    bound=-a[:,1]-24.*np.sin(a[:,18])
    free=(bound>0.)&(a[:,19]==0.)&(a[:,6]==0.)&(a[:,8]==0.)
    clear=np.flatnonzero(np.logical_and.accumulate(free[::-1])[::-1])
    last=np.flatnonzero(a[:,6]>0)
    f=a[:,6]>0.;regions=np.flatnonzero(np.diff(np.r_[False,f,False])).reshape(-1,2)
    q=dict(case=k,hz=hz,origin=sha(src),time_zero=t0,duration=len(a)/hz,common=common,script=sha(Path(__file__)),
     D_at_start_mm=float(z['D']),end_D_mm=a[-1,1],end_x_mm=a[-1,2],end_tilt_deg=np.degrees(a[-1,18]),
     end_bound_mm=bound[-1],first_staying_free_s=a[clear[0],0]-t0 if len(clear) else None,max_tilt_deg=np.degrees(max(a[:,18])),
     max_lateral_mm=max(a[:,17]),peak_guide_normal_N=max(a[:,19]),last_guide_N=a[-1,19],peak_thread_N=max(a[:,6]),
     peak_axial_speed_mm_s=max(abs(a[:,57])),peak_shield_radial_N=max(a[:,15]),end_thread_N=a[-1,6],
     recontacts=[dict(begin_s=a[i,0],duration_ms=1000*(j-i)/hz,peak_N=max(a[i:j,6]))for i,j in regions],
     true_clear_at_end=bool(free[-1]),max_pressure_residual_N=max(a[:,29]),trace_sha=hashlib.sha256(a.tobytes()).hexdigest())
    (out/(key+'.json')).write_text(json.dumps(q,ensure_ascii=False,allow_nan=False,indent=2,default=float)+'\n')
    np.savez_compressed(out/(key+'.npz'),trace=a,channels=names,drive=drive)
    print(key,q['end_D_mm'],q['max_tilt_deg'],q['peak_guide_normal_N'],q['true_clear_at_end'],flush=True)
if __name__=='__main__':
 if not __debug__:raise RuntimeError('assertions required')
 p=argparse.ArgumentParser();p.add_argument('k',choices=list('ABC'));p.add_argument('--hz',type=int,default=7680);p.add_argument('--common',action='store_true');p.add_argument('--dest',type=Path,required=True)
 a=p.parse_args();check(a.k,a.hz,a.dest,a.common)
