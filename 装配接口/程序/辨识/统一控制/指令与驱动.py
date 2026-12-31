"""Read-only. Do not confuse the command, wire[8:10], digit drive limits,
the 240 Hz estimated risk and digit resultant loads at each physics step."""
from pathlib import Path
import numpy as np,sys,json,csv,math
from 比对实参 import sha,write,report,read
def table(p):
    with p.open()as g:return [x for x in csv.DictReader(g)if None not in x.values()]
def raw(p,width,n=8):
    return np.memmap(p,'<f'+str(n),mode='r',shape=(p.stat().st_size//(width*n),width))
def maxrun(mask):
    edges=np.diff(np.r_[0,mask.astype('i'),0])
    return int(np.max(np.flatnonzero(edges==-1)-np.flatnonzero(edges==1),initial=0))
def wire(t):
    g=read(t/'start/start.json')['log'];x=t/'start/carry.npz';y=t/'finish/carry.npz'
    a=np.load(x)['wire'];u=float(np.rad2deg(a[9]));L=read(t/'input.json')['settings']['cell']
    assert u>=g['twist_degrees']-1.e-7 and a[9]>=abs(a[8])
    b=np.load(y)['wire']if y.exists()else None
    full=float(np.rad2deg(b[9]))if b is not None else None
    if full is not None:assert full>=u-1.e-8
    return dict(seek_command_peak_deg=g['max_twist_deg'],seek_physical_peak_deg=g['twist_degrees'],seek_swept_deg=g['swept_deg'],
        handoff_peak_deg=u,final_peak_deg=full,final_deg=float(np.rad2deg(b[8]))if b is not None else None,limit_deg=L['cable_turn_deg'],
        remaining_deg=None if b is None else L['cable_turn_deg']-full,origin=sha(x),final_sha=sha(y)if b is not None else None)
def observe(U,v,tag,final=False):
    t=U/v/'新策略/联试整程/整程'/tag;f=t/'finish';meter=t.with_name(tag+'-meter');folder=report/v/'地面'
    items=table(f/'trajectory.csv.forces')
    # Before fclose, the previous two meters may each have a partial buffer.
    head=round(float(items[0]['t0'])*1920)
    if final:assert head==sum((meter/(k+'.f64')).stat().st_size//176 for k in '01')
    q=raw(meter/'2.f64',22);g=raw(f/'trajectory.csv.guard',78);d=raw(t/'digits.f32',24,4)[head:]
    cap=np.float32(.060*240.*.9*.30)
    p=0;out=[];cmd=wire(t)
    for a in items:
        index=int(a['index']);act=int(a['act']);n=int(a['steps'])
        if index<0:continue
        s=p;p+=n
        if not n or p>min(len(q),len(d)):continue
        k=g[g[:,1]==index];w=d[s:p,3:6][:,::-1]
        top=float(abs(w).max());assert abs(top-float(a['max_drive_Nm']))<3.e-6,(index,top,a['max_drive_Nm'])
        if index<1 or not len(k):continue
        # Synchronous F1 F2 F3 order. Finite positive ceiling, not absolute torque of the ring.
        sat=w==cap;hits=sat.sum(0);y=q[s:p,[19,13,7]];normal=q[s:p,[17,11,5]]
        new=k[:,64:67][:,::-1];old=k[:,19:22][:,::-1];enc=k[:,10:13][:,::-1];risk=k[:,58:61][:,::-1]
        if not hits.sum() and act not in (0,5,6) and not (k[:,71]>0).any():continue
        out.append(dict(index=index,act=act,steps=n,t0=float(a['t0']),packets=len(k),stroke=bool(act==6),gripped_pause=bool(act==0 and k[:,7].max()),
            peak_drive_Nm=w.max(0).tolist(),positive_clamp_steps=hits.tolist(),longest_clamp_ticks=[maxrun(x)for x in sat.T],
            peak_contact_N=y.max(0).tolist(),normal_peak_sum_N=float(normal.sum(1).max()),flange_steps=int((q[s:p,[21,15,9]].max(1)>0).sum()),
            flag_packets=int((k[:,71]>0).sum()),peak_est_risk_N=risk.max(0).tolist(),effect_rad=(new[-1]-old[0]).tolist(),
            gross_close_rad=(new-old).clip(min=0.).sum(0).tolist(),max_storage_rad=(old-enc).max(0).tolist(),first_storage_rad=(old[0]-enc[0]).tolist(),
            last_storage_rad=(new[-1]-enc[-1]).tolist(),min_target_N=float(k[:,-1].min()),max_target_N=float(k[:,-1].max())))
    sat=d[:min(p,len(d)),3:6][:,::-1]==cap
    z=dict(tag=tag,version=v,program=sha(Path(__file__)),parameters=sha(t/'input.json'),hz=7680,packets_hz=240,frame='F1 F2 F3',
        data_order='reversed from simulation F3 F2 F1',wire=cmd,nominal_drive_cap_Nm=3.888,positive_clamp_steps=sat.sum(0).tolist(),
        total_s_by_digit=(sat.sum(0)/7680).tolist(),max_run_s_by_digit=[maxrun(a)/7680 for a in sat.T],events=table(f/'trajectory.csv.events'),stages=out)
    if final:
        h=read(t/'manifest.json');a=read(folder/'整程'/(tag+'.json'));r=a['receipt']
        assert head+p==a['steps']and p==r['late']==len(q)==len(d)
        assert sum(sum(x['positive_clamp_steps'])for x in out)==int(sat.sum())
        assert r['trial_manifest']==sha(t/'manifest.json')
        for n in ('digits.f32','finish/trajectory.csv.guard','finish/trajectory.csv.forces','start/carry.npz','finish/carry.npz'):
            assert sha(t/n)==h[n]
        assert r['current_input']==z['parameters']and a.get('events',[])==z['events']
        assert cmd['final_peak_deg'] is not None
        z.update(trial=r['trial_manifest'],verified_files={n:h[n]for n in ('digits.f32','finish/trajectory.csv.guard','finish/trajectory.csv.forces')})
        write(folder/'指令与驱动'/(tag+'.json'),z)
    print(v,tag,'twist',*[round(x,4)if x is not None else None for x in [cmd['seek_command_peak_deg'],cmd['seek_physical_peak_deg'],cmd['final_peak_deg']]],
       'cap_ms',np.round(sat.sum(0)/7.68,2))
    for x in out:
        if sum(x['positive_clamp_steps'])>0 or x['index']in (193,194,195):
            print(x['index'],x['act'],'cap ms',np.round(np.array(x['positive_clamp_steps'])/7.68,2),'close mrad',np.round(np.array(x['effect_rad'])*1000,2),'peak N',np.round(x['peak_contact_N'],2))
if __name__=='__main__':
    assert __debug__
    observe(Path(sys.argv[1]),*sys.argv[2:4],final='--closed'in sys.argv)
