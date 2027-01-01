"""Finish the *original* seven-channel input after the historical centre stop.
No jump to the final command, no increase in pulling force, no pose reset.
Only open runs have a remaining interval. A coarse run that never reaches
the centre criterion is tested separately by 退牙复查.py."""
import os,math,csv,hashlib,sys,json,argparse
import numpy as np
from pathlib import Path
from 连续台架 import root,sha,mj,register,motion,plan,names
def finish(k,hz,out):
 for key in ('BENCH_MAX_CLOSING_NM','BENCH_KEEP_FREE','J35_BEARING_LOG','B4_M2_TRACE'):os.environ.pop(key,None)
 inp=root/'验证/退出/起点'/f'{k}_{hz}_末.npz';src=np.load(inp,allow_pickle=False)
 mdl,meta,m,d,fn=register(k,hz,False)
 assert src['model_sha'].item()==sha(mdl/'model_provenance.json')
 p=root/f'验证/三维/{k}_{hz}.npz';assert src['main_sha'].item()==sha(p)
 with np.load(p,allow_pickle=False)as db:
    a=db['trace'];T,t,u=plan();assert np.array_equal(db['waveform'],u)
 mj.mj_setState(m,d,src['state'],mj.mjtState.mjSTATE_INTEGRATION)
 assert abs(d.time-a[-1,0])<1e-8 and len(a)==round(hz*d.time)
 start=len(a);end=round(hz*t[-1])
 if start==end:
    print('No omitted samples',k,hz);return
 assert start<end and a[-1,1]<=0. and a[-1,1]<=a[-1,2]
 mid=(np.arange(start,end)+.5)/hz
 cmd=np.column_stack([np.interp(mid,t,x)for x in u.T])
 file=out/(f'{k}_{hz}_前口.bin.tmp')
 file.write_bytes(b'')
 os.environ['J599_INLET_TRACE']=str(file)
 os.environ['BENCH_KEEP_FREE']='1';hist=src['history'].copy()
 out.mkdir(exist_ok=True,parents=True);s=out/f'{k}_{hz}_原驱动'
 try:b=motion(mdl/'finish/socket.bin',m,d,fn,cmd,hz//8,sys.stdout,history=hist)
 finally:
    os.environ.pop('BENCH_KEEP_FREE',None);os.environ.pop('J599_INLET_TRACE',None)
 inlet=np.fromfile(file,dtype='<f8').reshape(-1,6);file.unlink()
 force=inlet[inlet[:,3]>0]
 assert np.isfinite(b).all()and len(b)+len(a)==end and max(abs(b[:,0]-(np.arange(start,end)+1)/hz))<1.e-8
 assert min(b[:,2])> -1.5494 and max(b[:,18])<np.pi/2
 assert max(b[:,29])<1e-5 and min(b[:,6])>=0.
 # A separation certificate is sufficient but not necessary: use either a
 # separating plane normal to the socket axis, or the transverse envelope.
 axial=-b[:,1]-24.*np.sin(b[:,18])
 radius=np.hypot(b[:,77],b[:,78])
 lateral=radius-math.hypot(24.,31.)-math.hypot(23.,23.)
 limit=np.maximum(axial,lateral)
 reach=math.hypot(24.,31.)+math.hypot(23.,23.)
 outside=radius>reach
 assert not np.any(b[outside][:,[6,7,8,15,19,49,50,51,52]])
 assert np.max(np.abs(b[:,5]+b[:,46:49].sum(1)-b[:,53]-b[:,54]))<1.e-5
 is_free=np.flatnonzero((limit>0.)&(np.max(abs(b[:,[6,7,8,19,49,50,51,52]]),axis=1)<=1.e-12))
 holdtime=np.flatnonzero(np.diff(np.r_[False,(limit>0.)&(np.max(abs(b[:,[6,7,8,19,49,50,51,52]]),axis=1)<=1.e-12),False])).reshape(-1,2)
 # Do not require zero load at an internal rear ramp. It does not touch the socket.
 free=(limit>0.)&(np.max(abs(b[:,[6,7,8,19,49,50,51,52]]),axis=1)<=1.e-12)
 ii=np.flatnonzero(np.logical_and.accumulate(free[::-1])[::-1])
 q=dict(case=k,hz=hz,program=sha(Path(__file__)),source=sha(inp),main=sha(p),count=len(b),whole_steps=end,start_s=d.time-len(b)/hz,end_s=b[-1,0],end_D_mm=b[-1,1],end_x_mm=b[-1,2],max_tilt_deg=np.degrees(max(b[:,18])),last_rim_bound_mm=limit[-1],last_axial_bound_mm=axial[-1],last_lateral_bound_mm=lateral[-1],
        max_radial_offset_mm=max(radius),certified_offside_steps=int(outside.sum()),first_clear_ms=(is_free[0]+1)*1000./hz if len(is_free)else None,
        disjoint_intervals_ms=[[1000.*(i+1)/hz,1000.*j/hz]for i,j in holdtime],
        final_decoupled=bool(not b[-1,19] and not b[-1,6] and not b[-1,8]),
        peak_guide_N=max(b[:,19]),peak_thread_N=max(b[:,6]),first_guaranteed_clear_s=b[ii[0],0]if len(ii)else None,extra_to_clear_ms=1000.*(ii[0]+1)/hz if len(ii)else None,
        inlet_loaded_steps=len(force),inlet_force_peak_N=max(force[:,3],default=0.),
        inlet_moment_peak_Nm=max(abs(force[:,4]),default=0.),inlet_first_s=force[0,0]if len(force)else None,
        inlet_first_after_ms=1000.*(force[0,0]-a[-1,0])if len(force)else None,deepest_inlet_mm=-min(inlet[:,2],default=0.),inlet_max_station_mm=max(force[:,5],default=0.),
        final_clear=bool(free[-1]),trace_sha=hashlib.sha256(b.tobytes()).hexdigest(),drive_sha=hashlib.sha256(cmd.tobytes()).hexdigest())
 print(q,flush=True)
 np.savez_compressed(s.with_suffix('.npz'),trace=b,drive=cmd,channels=names,inlet=inlet,inlet_names=['t_s','patches','min_gap_mm','normal_N','moment_Nm','max_station_mm'])
 s.with_suffix('.json').write_text(json.dumps(q,ensure_ascii=False,allow_nan=False,default=float,indent=2)+'\n')
 with s.with_suffix('.csv').open('w',encoding='utf-8-sig',newline='')as fp:
    w=csv.writer(fp);w.writerow(['time_s','D_mm','x_mm','angle_rad','tilt_deg','clearance_bound_mm','thread_N','guide_N','pair_count'])
    for i in np.unique(np.r_[np.arange(0,len(b),max(1,hz//400)),len(b)-1,ii[:1]]):
        w.writerow([*b[i,:4],np.degrees(b[i,18]),limit[i],b[i,6],b[i,19],b[i,8]])
if __name__=='__main__':
 if not __debug__:raise RuntimeError('assertions required')
 p=argparse.ArgumentParser();p.add_argument('case',choices=list('ABC'));p.add_argument('--hz',type=int,default=7680);p.add_argument('--dest',type=Path,required=True)
 z=p.parse_args();finish(z.case,z.hz,z.dest)
