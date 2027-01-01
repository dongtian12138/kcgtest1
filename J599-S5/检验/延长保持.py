"""Extend dwell with all seven drive inputs disabled. Same checkpoint and
original commands until complete release. 2 s is a diagnostic interval only."""
from 连续台架 import root,plan,motion,register,mj,names,sha
from pathlib import Path
import csv,math,numpy as np,os,json,sys,argparse
hz=7680
def hold(k,limited,dest):
    for key in ('BENCH_KEEP_FREE','BENCH_MAX_CLOSING_NM','J35_BEARING_LOG','B4_M2_TRACE'):os.environ.pop(key,None)
    mode='150' if limited else '自由'
    label=k+'_'+mode
    dest.mkdir(exist_ok=True,parents=True)
    mdl,meta,m,d,fn=register(k,hz,False)
    src=root/'验证/限扭'/(k+'_4秒.npz')
    old=root/('验证/限扭/'+k+'_150.npz' if limited else '验证/三维/'+k+'_7680.npz')
    init=np.load(src,allow_pickle=False)
    assert init['model_sha'].item()==sha(mdl/'model_provenance.json')
    h=init['history'].copy();mj.mj_setState(m,d,init['state'],mj.mjtState.mjSTATE_INTEGRATION)
    assert abs(d.time-4.)<1.e-8
    T,t,u=plan();begin=T+.37;end=begin+2.
    mid=(np.arange(4*hz,round(end*hz))+.5)/hz
    cmd=np.column_stack([np.interp(mid,t,x)for x in u.T])
    assert max(abs(cmd[(mid>=begin)&(mid<=T+.61)][:,[0,1,2,3,5,6]]).ravel())==0.
    cmd[mid>=begin,:]=0.
    if limited:os.environ['BENCH_MAX_CLOSING_NM']='1.5'
    try:a=motion(mdl/'finish/socket.bin',m,d,fn,cmd,1920,sys.stdout,history=h,checkpoints=dest/('.'+label))
    finally:os.environ.pop('BENCH_MAX_CLOSING_NM',None)
    win=a[a[:,0]>=begin]
    assert np.all(win[:,5]==0.) and max(win[:,29])<1.e-5 and max(win[:,42])<.001
    assert np.all(np.isfinite(win)) and np.max(abs(win[:,26]))<1.e-8
    assert abs(win[-1,0]-end)<1./hz
    z=np.flatnonzero(win[:,7]<=0.);i=z[0] if len(z)else -1
    matched=0
    if old.exists():
        ref=np.load(old,allow_pickle=False)['trace']
        if not limited:ref=ref[4*hz:round(hz*(T+.61))]
        assert np.array_equal(a[:len(ref)],ref)
        matched=len(ref)
    row=dict(stage=mode,variant=k,source_sha256=sha(src),script_sha256=sha(Path(__file__)),
        hz=hz,requested_start_s=begin,first_time_s=win[0,0],last_time_s=win[-1,0],elapsed_s=2.,
        prefix_matching_rows=matched,trace_sha256=__import__('hashlib').sha256(a.tobytes()).hexdigest(),
        window_min_N=min(win[win[:,0]<=begin+.23,7]),start_N=win[0,7],end_N=win[-1,7],whole_min_N=min(win[:,7]),thread_min_N=min(win[:,6]),
        stroke_min_mm=min(win[:,1]),stroke_end_mm=win[-1,1],sleeve_angle_change_deg=np.degrees(win[-1,3]-win[0,3]),
        unload_drift_mm=win[-1,1]-win[0,1],first_zero_after_s=win[i,0]-begin if i>=0 else None,steps_open=int(len(z)),max_off_input_Nm=float(max(abs(win[:,5]))),
        pair_min=int(min(win[:,8])),peak_not_closed_error_N=max(win[:,29]),keeps_metal_contact=bool(len(z)==0 and min(win[:,6])>0 and min(win[:,8])==meta['metal_pairs']))
    print(row,flush=True)
    np.savez_compressed(dest/(label+'.npz'),trace=a,channels=names)
    (dest/(label+'.json')).write_text(json.dumps(row,ensure_ascii=False,default=float,allow_nan=False,indent=2)+'\n')
    with (dest/(label+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        ix=np.unique(np.r_[np.arange(0,len(win),38),win[:,7].argmin(),len(win)-1])
        w=csv.writer(f);w.writerow(['after_s','D_mm','x_mm','angle_deg','torque_Nm','shoulder_N','thread_N','pairs','strip_N','lip_N']);w.writerows([[r[0]-begin,r[1],r[2],math.degrees(r[3]),r[5],r[7],r[6],r[8],r[51],r[95]]for r in win[ix]])
if __name__=='__main__':
 if not __debug__:raise RuntimeError('assertions required')
 p=argparse.ArgumentParser();p.add_argument('tag',choices=list('ABC'));p.add_argument('--limited',action='store_true');p.add_argument('--dest',type=Path,required=True)
 z=p.parse_args();hold(z.tag,z.limited,z.dest)
