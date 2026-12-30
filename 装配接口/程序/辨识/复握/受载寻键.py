"""Audit actual loaded motion, do not infer it from the requested half arc.
The archived 240 Hz tape is coarser than the integration-step counters.
All true shell poses, axial reactions and contact flags are post-hoc only.
"""
from pathlib import Path
import numpy as np,sys,json,hashlib,itertools,math
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def gaps(x,span):
    a=np.unique(np.floor(x*10).astype(int));lo=int(np.floor(span.min()*10));hi=int(np.floor(span.max()*10))
    a=a[(a>=lo)&(a<=hi)]
    b=np.diff(np.r_[lo-1,a,hi+1])-1;k=int(b.argmax())
    return dict(bins=len(a),travel_bins=hi-lo+1,max_missing_bins=int(b[k]),unvisited_total_deg=float((hi-lo+1-len(a))/10.),
          max_gap_from_deg=float(lo/10. if k==0 else (a[k-1]+1)/10.),max_gap_to_deg=float((hi+1)/10. if k==len(a)else a[k]/10.))
def evaluate(r,ev):
    t=r/'start';s=read(t/'start.json');d=s['log']
    with np.load(t/'tap.npz')as u:samples=dict(zip(u['columns'],u['values'].T))
    time=samples['step']/1920.;assert np.all(np.diff(samples['step'])==8)
    mode=samples['stage'].astype(int);angles=np.rad2deg(np.unwrap(samples['pose_c']))
    z=-samples['pose_z'];tilt=np.hypot(np.sin(samples['pose_a']),np.sin(samples['pose_b']))
    least=z-.76201-18.84*tilt
    def at(i):
        return dict(packet=int(i),seconds=float(time[i]),body_angle_deg=float(angles[i]),depth_mm=float(z[i]),
           radius_mm=float(np.hypot(samples['pose_x'][i],samples['pose_y'][i])),lower_key_mm=float(least[i]),
           wrist_readback_deg=float(np.degrees(samples['encoder_c'][i])),reaction_N=float(samples['socket_z'][i]))
    stages=[]
    for code,idx in itertools.groupby(range(len(mode)),key=lambda i:mode[i]):
        vec=list(idx)
        if code not in (5,6,9):continue
        a,b=vec[0],vec[-1]
        stages.append(dict(mode={5:'seek',6:'verify',9:'unstick'}[code],first=at(a),last=at(b),
                      loaded_packets=int((samples['socket_z'][a:b+1]>.01).sum()),advance_mm=float(z[b]-z[a])))
    seek=mode==5;search=seek|(mode==6);positive=samples['socket_z']>.01
    actual=angles[seek]
    ref=s['log']['kinematic_trials'][-1];selected=ref['selected']
    valid,=[m for m in ref['ledger']if m['shift']==selected and m['result']=='OK']
    assert abs(selected-s['case']['axis_shift_deg'])<1.e-9 and valid['minimum_margin']>=.5
    assert valid['angular_need']<=s['job']['cable_turn_deg']and d['reason']=='DEPTH'
    pos=[]
    for h in [.15,.85]:
        i=int(np.flatnonzero(least>h)[0]);pos.append(dict(h=h,prior=at(i-1),first=at(i)))
    src={k:sha(t/k)for k in ['start.json','tap.npz','poses.npy','carry.npz']}
    out=dict(case=r.name,after_only=True,scored=False,checked_start=src,code=sha(Path(__file__)),reported=d['reason'],rate=240,
        counter_rate=1920,pressed_bins=d['pressed_bins'],swept_bins=d['swept_bins'],measured_sweep_deg=d['swept_deg'],
        full_span_deg=float(np.ptp(angles)),requested_shift=s['job']['shift'],selected_shift=selected,screen=valid,
        tracking_reserve_deg=1.,limits_deg=[selected-s['job']['arc'],selected+s['job']['arc']],
        elbow=d['elbow'],actual_arm_min_margin_deg=d['actual_margin_deg'],max_twist_deg=d['max_twist_deg'],
        loaded_seek=gaps(angles[seek&positive],actual),loaded_including_verify=gaps(angles[search&positive],actual),
        through=pos,first_trigger_s=d['trigger_t'],confirmation_s=d['declared'],end=at(-1),end_reported_mm=d['end_depth'],stages=stages)
    assert abs(out['end']['depth_mm']-d['end_depth'])<1e-7
    ev.mkdir(exist_ok=True,parents=True);(ev/(r.name+'.json')).write_text(json.dumps(out,indent=1,ensure_ascii=False,allow_nan=False)+'\n')
    print(selected,valid['minimum_margin'],out['loaded_seek'],[(p['h'],round(p['first']['seconds'],4))for p in pos])
if __name__=='__main__':
    assert __debug__;evaluate(Path(sys.argv[1]),Path(sys.argv[2]))
