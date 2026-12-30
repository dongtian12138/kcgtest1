"""Ground trial observables, evaluated after completion. Measure the axial
moment that the three tips actually exert on the sleeve, never the arm command.
For comparison keep the pre-shoulder coaxial estimate as a separate field.
"""
from pathlib import Path
import numpy as np,json,csv,sys
from 峰值 import digest,read
base=Path(__file__).resolve().parents[1]
def peak_window(torque,N,t,duration_s):
    m=max(1,int(round(duration_s/np.median(np.diff(t)))))
    u=np.r_[0.,np.cumsum(torque)]
    mean=(u[m:]-u[:-m])/m
    i=int(np.argmax(mean))
    return dict(length_steps=m,mean_Nm=float(mean[i]),from_s=float(t[i]),to_s=float(t[i+m-1]),mean_sleeve_normal_N=N[i:i+m].mean(0).tolist())
def evaluate(asset,folder,destination=None):
    meta=read(asset/'model_provenance.json')
    key=folder.name
    p=folder.with_name(key+'-meter');s=read(p/'summary.json')
    assert s['evidence_sha']==digest(folder/'result.json')
    f=read(folder/'result.json')
    if 'finish'not in s['stages']:return
    assert s['stages']['finish']['file_sha256']==digest(p/'2.f64')
    val=np.memmap(p/'2.f64',mode='r',dtype='<f8').reshape(-1,22)
    t=val[:,0];steps=val[:,1];delta=np.diff(val[:,3])
    a=val[:,4:].reshape(-1,3,6)
    N=a[:,:,1];torques=a[:,:,4]*.001
    T=torques.sum(1)
    assert len(N)==s['stages']['finish']['steps']and np.all(abs(np.diff(t)-steps[1:])<1.e-9)
    W=torques[1:]*delta[:,None]
    bend=meta['law']['material']
    reference=base/('验证/三次'if 'observed_turn'in meta else '验证')
    comp=[r for r in csv.DictReader((reference/'慢速载荷/边界对照.csv').open(encoding='utf-8-sig'))if r['model']==meta['target'] and float(r['G_MPa'])==bend['G_ring']==bend['G_lip']and float(r['mu_thread'])==bend['mu_thread']]
    assert len(comp)==1
    q=comp[0]
    obs={}
    for ms in [0.,1.,5.,20.]:
        obs[str(round(ms))]=peak_window(T,N,t,.001*ms)
    k=int(np.argmax(T));pmax=int(np.argmax(N.sum(1)))
    rec=dict(key=key,model=meta['target'],status=f['outcome'],G_MPa=bend['G_ring'],normal_peak_at_contact_N=N.max(axis=0).tolist(),
        positive_drive_peak_Nm=float(T[k]),peak_time_s=float(t[k]),drive_peak_individual_Nm=torques[k].tolist(),sum_normal_at_peak_N=float(N[k].sum()),
        peak_sum_normal_N=float(N[pmax].sum()),peak_sum_time_s=float(t[pmax]),drive_when_peak_sum_Nm=float(T[pmax]),
        positive_work_J=float(W.sum(1).clip(min=0.).sum()),negative_work_J=float(W.sum(1).clip(max=0.).sum()),net_work_per_finger_J=W.sum(0).tolist(),
        raw_sha256=s['stages']['finish']['file_sha256'],windows_ms=obs,coaxial_reference=q)
    if destination is None:destination=base/'验证/传扭'
    destination.mkdir(parents=True,exist_ok=True)
    (destination/(key+'.json')).write_text(json.dumps(rec,ensure_ascii=False,indent=2))
    print(key,'hand peak / 5ms / 20ms / coaxial nominal at mean and peak detent',np.round([T[k],obs['5']['mean_Nm'],obs['20']['mean_Nm'],float(q['effort_at_mean_lock_Nm']),float(q['effort_at_peak_lock_Nm'])],4),flush=True)
    return rec
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('build',type=Path);p.add_argument('run',type=Path);p.add_argument('--out',type=Path)
    u=p.parse_args();evaluate(u.build,u.run,u.out)
