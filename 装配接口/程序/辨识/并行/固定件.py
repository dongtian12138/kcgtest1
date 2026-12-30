"""Separate supports on the flange from loads transmitted to the plug.
Cross-check the two original force ledgers. The vector total includes both
world-frame contributions. All diagnostics are passive."""
import sys,json,csv,numpy as np,mujoco as mj
from pathlib import Path
from 同起点 import table,sha,read
def run(trial,p,dst):
    tag=trial.name;mode=p.name
    spec=read(p.parent/'plan.json');j=spec['at']+15
    assert not spec['scored'] and spec['manifest']==sha(trial/'manifest.json')
    assert not read(p/'run.json')['warnings']
    actions=[r for r in table(p/'trace.csv.forces')if int(r['index'])>=0]
    start=sum(int(a['steps'])for a in actions if int(a['index'])<j)
    row=next(a for a in actions if int(a['index'])==j)
    stop=start+int(row['steps'])
    m=mj.MjModel.from_binary_path(str(trial/'start/live.mjb'))
    assert sha(trial/'start/live.mjb')==read(trial/'manifest.json')['start/live.mjb']
    n=sum(int(a['steps'])for a in actions)
    f=np.memmap(p/'2.f64','<f8','r').reshape(-1,22);assert len(f)==n
    info=np.fromfile(p/'digits.f32.fixture','<f8').reshape(-1,18)
    q=info[(info[:,0]>=start)&(info[:,0]<stop)&(info[:,4]>0)]
    steps=q[:,0].astype(int)
    assert len(q)==0 or np.max(abs(f[steps,0]-q[:,1]))<1.e-7
    y=np.memmap(p/'digits.f32','<f4','r').reshape(-1,24)
    xyz=y[start:stop,15:].astype(float).reshape(-1,3,3)[:,::-1]
    marker=f[start:stop]
    assert np.max(abs(np.linalg.norm(xyz,axis=2)-marker[:,[19,13,7]]))<1.e-5
    net=np.zeros_like(xyz);N=np.zeros(xyz.shape[:2])
    np.add.at(N,(steps-start,2-q[:,3].astype(int)),q[:,4])
    np.add.at(net,(steps-start,2-q[:,3].astype(int)),q[:,15:18])
    assert np.max(abs(N-marker[:,[21,15,9]]))<1.e-8
    peak=lambda w:np.linalg.norm(w,axis=-1).max(0).tolist()
    direct=marker[:,[17,11,5]]>0.
    which=np.flatnonzero((N>0).any(axis=1))
    where=sorted(set((m.geom(int(a)).name,m.geom(int(b)).name) for a,b in q[:,13:15]))
    signature={k:sha(p/k)for k in ['2.f64','digits.f32','digits.f32.fixture','trace.csv.forces','trace.csv.events','trace.csv.guard']}
    observed=[]
    for x in table(p/'trace.csv.events'):
        if int(x['index'])!=j or float(x['event'])<1:continue
        guard=np.memmap(p/'trace.csv.guard','<f8','r').reshape(-1,78)
        k=np.where(guard[:,0]==int(x['step']))[0].item()
        risk=guard[k-3:k+1,58:61][:,::-1]
        observed.append(dict(event=x,risks_N_F123=risk.tolist(),invalid=guard[k-3:k+1,9].tolist(),peak_channel=(1+risk.argmax(axis=1)).tolist()))
    active=np.all(direct,axis=1)&~(N>0).any(axis=1)
    torque=marker[:,[20,14,8]].sum(1)*.001
    window=768;selected=None
    if len(active)>=window:
        legal=np.convolve((~active).astype(int),np.ones(window,dtype=int),mode='valid')==0
        if legal.any():
            acc=np.cumsum(np.r_[0.,torque]);T=(acc[window:]-acc[:-window])/window
            sel=np.argmax(np.where(legal,T,-np.inf));selected=dict(begin=int(sel),end=int(sel+window),value_Nm=float(T[sel]))
    tick=int(np.argmax(marker[:,15]))
    out=dict(name=tag,mode=mode,action=j,steps=stop-start,scored=False,trial=spec['manifest'],code=sha(Path(__file__)),signals=signature,
        contact_steps=(N>0).sum(axis=0).tolist(),first_step=int(which[0])if len(which)else None,last_step=int(which[-1])if len(which)else None,
        fixture_normal_peak_N=N.max(axis=0).tolist(),fixture_pairs=where,fixture_peak_N=peak(net),object_peak_N=peak(xyz),combined_peak_N=peak(xyz+net),
        ring_touch_fraction=direct.mean(axis=0).tolist(),three_fraction=float(np.all(direct,axis=1).mean()),
        three_without_flange=float(active.mean()),moment_100ms_all_three_no_flange=selected,alarms=observed,
        stop_max_N=float(row['max_stop']),spin_deg=float(np.rad2deg(float(row['spin1'])-float(row['spin0']))),
        depth_gain_mm=float(row['depth1'])-float(row['depth0']),F2_sample=dict(step=tick,object=xyz[tick,1].tolist(),fixture=net[tick,1].tolist()))
    print(tag,mode,out['contact_steps'],np.round(out['fixture_normal_peak_N'],3),np.round(out['combined_peak_N'],3),selected,flush=True)
    dst.mkdir(exist_ok=True,parents=True);(dst/(tag+'_'+mode+'.json')).write_text(json.dumps(out,indent=1,ensure_ascii=False,allow_nan=False)+'\n')
if __name__=='__main__':
    if not __debug__:raise SystemExit('require assertions')
    for directory in sys.argv[3:]:
        p=Path(directory)
        if (p/'run.json').exists():run(Path(sys.argv[1])/p.parent.name,p,Path(sys.argv[2]))
