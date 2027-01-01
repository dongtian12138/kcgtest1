"""One finite-thread, free-body cross-check of the ten-second 200° reversal.
The long 10/10/10 s experiment is in 换向与游隙.py. No pose commands are applied to
the nut or body, only torque through the finite stiffness drive, then torque and damping."""
import numpy as np,math,hashlib,json,argparse,csv,os,sys
from pathlib import Path
from 连续台架 import D,register,motion,sha,root,mj,plan,names
def trial(out):
    for key in ('BENCH_KEEP_FREE','BENCH_MAX_CLOSING_NM','J35_BEARING_LOG','B4_M2_TRACE'):os.environ.pop(key,None)
    probe=root/'验证/三维换向/来向.npz';hz=7680
    mdl,metadata,m,d,fn=register('A',hz,False)
    with np.load(probe,allow_pickle=False)as z:
        assert z['model_sha'].item()==sha(mdl/'model_provenance.json')
        mj.mj_setState(m,d,z['state'],mj.mjtState.mjSTATE_INTEGRATION)
        mem=z['history'].copy()
        ph=float(z['first_touch_rad']);from_rad=float(z['heading_rad']);stop=float(z['time_s'])
        assert abs(d.time-stop)<1e-9 and not mem.any()
    T,t,u=plan();old=np.interp(stop,t,u[:,4]);goal=ph+math.radians(200.)+(old-from_rad)
    dur=abs(math.degrees(goal-old))/45.+.25
    s=(np.arange(round(hz*(dur+.2+.35)))+.5)/hz;w=np.clip(s/dur,0.,1.)
    release=1.-.5*(1.-np.cos(math.pi*np.clip((s-dur-.2)/.12,0.,1.)))
    cmd=np.zeros((len(s),7));cmd[:,4]=old+(goal-old)*(w-np.sin(2*math.pi*w)/(2*math.pi));cmd[:,3]=3500.*release;cmd[:,5]=30.*release;cmd[:,6]=.075*release
    out.mkdir(exist_ok=True,parents=True)
    a=motion(mdl/'finish/socket.bin',m,d,fn,cmd,1920,sys.stdout,history=mem,checkpoints=out/'.prepare')
    load=json.loads((root/'验证/同轴/换向/A_128000.json').read_text())['loads']
    single=load['single_running_Nm']
    assert abs(load['small_Nm']-single-.03*math.tau/10.)<1.e-10
    hold=single+.030*math.tau/10.
    npulse=round(.03*hz)
    force=np.zeros((npulse+round(10.*hz),7));force[:,5]=30.;force[:npulse,2]=-250.;force[npulse:,2]=-1000*hold
    b=motion(mdl/'finish/socket.bin',m,d,fn,force,1920,sys.stdout,history=mem,checkpoints=out/'.pulse')
    assert not mem.any() and max(a[:,7])==0 and max(b[:,7])==0
    assert len(b)==len(force)
    q=dict(case='A',hz=hz,source=sha(probe),first_contact_angle_deg=math.degrees(ph),start_after_touch_deg=math.degrees(a[-1,3]-ph),
            initial_speed_rad_s=a[-1,4],pulse_s=npulse/hz,pulse_Nm=.25,hold_s=(len(b)-npulse)/hz,hold_input_Nm=hold,
            pulse_deg=math.degrees(a[-1,3]-b[npulse-1,3]),hold_deg=math.degrees(b[npulse-1,3]-b[-1,3]),
            overall_deg=math.degrees(a[-1,3]-b[-1,3]),body_out_mm=a[-1,1]-b[-1,1],x0_mm=a[-1,2],x1_mm=b[-1,2],
            nut_out_mm=a[-1,1]-a[-1,2]-b[-1,1]+b[-1,2],max_lateral_mm=max(b[:,17]),peak_tilt_deg=math.degrees(max(b[:,18])),
            final_speed_rad_s=b[-1,4],last_200ms_deg=math.degrees(b[-round(.2*hz),3]-b[-1,3]),grip_controller=False)
    q['at_2_25_s_deg']=math.degrees(a[-1,3]-b[npulse+round(2.25*hz)-1,3])
    q['shaft_at_2_25_s_rad_s']=b[npulse+round(2.25*hz)-1,4]
    q['source_sha']=sha(Path(__file__))
    equivalent=q['overall_deg']*7.62/360.
    q['equivalent_lead_mm']=equivalent
    q['switch_mm']=equivalent-q['nut_out_mm']
    q['nominal_flank_gap_mm']=D.G.backlash
    q['last_sleeve_load_N']=float(b[-1,64])
    q['rear_pad_onset_s']=float((np.flatnonzero(b[:,64]>.01)[0]+1)/hz) if np.any(b[:,64]>.01)else None
    print(q,flush=True)
    out.mkdir(exist_ok=True,parents=True)
    (out/'实牙换向.json').write_text(json.dumps(q,ensure_ascii=False,indent=2,allow_nan=False,default=float)+'\n')
    with (out/'实牙换向.csv').open('w',encoding='utf-8-sig',newline='')as fp:
        w=csv.writer(fp);w.writerow(names);w.writerows(np.vstack([a[::64],a[-1],b[:npulse:8],b[npulse-1],b[npulse::32],b[-1]]))
    np.savez_compressed(out/'实牙换向.npz',approach=a,reverse=b,drive=np.vstack([cmd,force]),channels=names)
    for k in ['.prepare','.pulse']:
        for f in (out/k).glob('chunk_*.npz'):f.unlink()
        if not any((out/k).iterdir()):(out/k).rmdir()
if __name__=='__main__':
 if not __debug__:raise RuntimeError('requires assertions')
 parser=argparse.ArgumentParser();parser.add_argument('--dest',type=Path,required=True)
 trial(parser.parse_args().dest)
