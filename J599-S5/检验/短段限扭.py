"""Reuse the exact saved state at 4.0 s before a limiting branch.
The cap acts on the external drive only. No controller observations or model edits."""
from pathlib import Path
import numpy as np,sys,hashlib,os,argparse,json,csv
from 连续台架 import root,mj,plan,register,motion,sha,te,names
def branch(k,level,out):
    for name in ['BENCH_KEEP_FREE','BENCH_MAX_CLOSING_NM','J35_BEARING_LOG','B4_M2_TRACE']:os.environ.pop(name,None)
    hz=7680
    src=root/'验证/限扭'/(k+'_4秒.npz')
    with np.load(src,allow_pickle=False)as r:
        assert r['model_sha'].item()==sha(root/'装配'/k/'model_provenance.json')
        state=r['state'];history=r['history'].copy();prior=float(r['peak_to_date'])
    assert not history.any() and prior<level
    z,card,m,d,fn=register(k,hz,False)
    mj.mj_setState(m,d,state,mj.mjtState.mjSTATE_INTEGRATION)
    assert abs(d.time-4.)<1.e-8
    T,t,u=plan();off=4*hz
    end=round((T+.61)*hz)
    mid=(np.arange(off,end)+.5)/hz
    inputs=np.column_stack([np.interp(mid,t,x)for x in u.T])
    os.environ['BENCH_MAX_CLOSING_NM']=str(level)
    try:a=motion(z/'finish/socket.bin',m,d,fn,inputs,1920,sys.stdout,history=history)
    finally:os.environ.pop('BENCH_MAX_CLOSING_NM',None)
    h=(a[:,0]>=T+.37)&(a[:,0]<=T+.60)
    assert max(abs(a[h,5]))==0. and max(a[:,5])<=level+1e-12
    assert max(a[:,43])==0. and max(a[:,31])<1.e-7 and max(a[:,44])<1.e-6
    seat=np.flatnonzero(a[:,7]>0)
    case=k+'_'+('参考'if level<1. else '150')
    out.mkdir(exist_ok=True,parents=True)
    result=dict(build=k,cap_Nm=level,start_s=4.,last_s=a[-1,0],stand_hz=hz,history_before_peak_Nm=prior,initial_sha=sha(src),
              max_depth_mm=max(a[:,1]),peak_Nm=max(a[:,5]),first_metal_s=(a[seat[0],0] if len(seat)else None),hold_n=int(h.sum()),max_off_torque_Nm=max(abs(a[h,5])),
              min_stop_N=min(a[h,7]),min_thread_N=min(a[h,6]),min_pairs=min(a[h,8]),min_depth_hold_mm=min(a[h,1]),max_open_thrust_N=max(a[:,43]),
              held=bool(min(a[h,7])>0 and min(a[h,6])>0 and min(a[h,8])==card['metal_pairs']),off_peak_seal_N=max(a[h,50]),
              source_sha=sha(Path(__file__)),trace_sha=hashlib.sha256(a.tobytes()).hexdigest())
    print(result,flush=True)
    (out/(case+'.json')).write_text(json.dumps(result,ensure_ascii=False,indent=2,default=float,allow_nan=False)+'\n')
    np.savez_compressed(out/(case+'.npz'),trace=a,channels=names)
    with (out/(case+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(names);w.writerows(a[np.unique(np.r_[np.arange(0,len(a),32),np.argmax(a[:,5]),np.argmax(a[:,7]>0),len(a)-1])])
if __name__=='__main__':
    if not __debug__:raise RuntimeError('requires assertions')
    a=argparse.ArgumentParser();a.add_argument('k',choices=['TE']if te else list('ABC'));a.add_argument('--dest',type=Path,required=True);p=a.parse_args()
    branch(p.k,1.5,p.dest)
    if p.k=='C':branch(p.k,.878387391982486,p.dest)
