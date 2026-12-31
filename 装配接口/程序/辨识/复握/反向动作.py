"""Separate actual rotation from open wrist reset and keep both axial
coordinates. A measured reversal does not prescribe any extra motion.
All entries are retrospective and use only the archived trajectory clock.
"""
from pathlib import Path
import csv,sys,hashlib,json
import numpy as np,pandas as pd
from 位移拆分 import read,sha,measures
def excursion(y):
    if not len(y):return None
    a=np.maximum.accumulate(y)-y
    i=int(a.argmax());k=int(y[:i+1].argmax())
    return k,i
def trial(p):
    t=p/'finish/trajectory.csv';pfx=p/'finish/trajectory.csv.policy'
    manifest=read(p/'manifest.json')
    if not pfx.is_file():pfx=p.parents[1]/'工况'/p.name/'finish/trajectory.csv.policy'
    assert manifest['finish/trajectory.csv']==sha(t)
    assert manifest['finish/trajectory.csv.policy']==sha(pfx)
    a=pd.read_csv(t,usecols='t index act age item_z item_angle item_tx item_ty nut_z nut_angle nut_tx nut_ty hand_angle command_angle spin play ring_normal thread_normal'.split())
    arm=pd.read_csv(pfx);turns=arm.loc[arm.record=='turn']
    if turns.empty:return None
    first=int(turns.iloc[0]['index']);a=a[a['index']>=first].reset_index(drop=True)
    values={}
    for name,key,sg in [('ring_seat','nut_angle',1.),('body_seat','item_angle',-1.),('spin_after','spin',1.),
                        ('hand_seat','hand_angle',-1.),('setpoint','command_angle',-1.)]:
        values[name]=sg*np.rad2deg(np.unwrap(a[key].to_numpy()))
    # Pose::values uses Rx Ry Rz. The two local z axes are opposite,
    # so the change about the ring axis is nut_angle + item_angle.
    # Both poses are pre-step. spin is sampled after that same step.
    angle=lambda x:np.angle(np.exp(1j*x))
    flip=angle(a.item_tx-a.nut_tx+np.pi)
    assert max(abs(flip))<1.e-8 and max(abs(a.item_ty+a.nut_ty))<1.e-8
    values['ring_body']=values['ring_seat']-values['body_seat']
    clock=np.rad2deg(angle(a.nut_angle+a.item_angle-a.spin-np.pi))
    def between(start,stop):
        f=a.iloc[start];g=a.iloc[stop];scope=a.iloc[start:stop+1]
        dr=f.nut_z-g.nut_z;dc=f.item_z-g.item_z
        q=measures(dr,dc,dr-dc)
        delta={name+'_deg':float(k[stop]-k[start])for name,k in values.items()}
        return dict(t0_s=float(f.t),t1_s=float(g.t),start=int(f['index']),end=int(g['index']),
             positive_ring_frames=int((scope.ring_normal>0).sum()),samples=len(scope),
             thread_observed_frames=int((scope.thread_normal>0).sum()),min_normal_N=float(scope.ring_normal.min()),
             local_slide_change_mm=float(g.play-f.play),**q,**delta)
    main=[];loaded=[];free=[]
    for index,w in a.groupby('index',sort=False):
        k=int(w['act'].iloc[0]);v=between(int(w.index[0]),int(w.index[-1]))
        if k==6:
            r=turns.loc[turns['index']==index].iloc[0];v['commanded_turn_deg']=float(r['command_deg'])
            main.append(v)
        elif v['hand_seat_deg']<0. and v['positive_ring_frames']==0:free.append(v)
        # No dead-zone threshold. Measure the largest actual drawdown
        # over consecutive frames reporting positive ring normal force.
        mask=w.ring_normal.to_numpy()>0.
        starts=np.flatnonzero(mask&~np.r_[False,mask[:-1]])
        stops=np.flatnonzero(mask&~np.r_[mask[1:],False])
        for j,l in zip(starts,stops):
            if j==l:continue
            loc=w.index[j];u,v=excursion(values['ring_body'][loc:w.index[l]+1])
            if u!=v:loaded.append(between(int(loc+u),int(loc+v)))
    drop={name:between(*excursion(w))for name,w in values.items()}
    neg=[v for v in main if v['commanded_turn_deg']<0.]
    assert len(main)==len(turns)
    return dict(trial=p.name,raw=sha(t),policy=sha(pfx),result=sha(p/'result.json'),
      count=len(a),first_turn=first,max_within_step_deg=float(abs(clock).max()),pose_at="begin",spin_at="end",turns=main,commanded_negative=neg,
      largest_open_reset=min(free,key=lambda v:v['hand_seat_deg'])if free else None,
      largest_loaded_reversal=min(loaded,key=lambda v:v['ring_body_deg'])if loaded else None,
      largest_backward=drop,ends=between(0,len(a)-1),sampling='logged motion samples, not substep extrema')
def collect(z,out):
    records=[]
    for version,folder in [('基准复握','终检版'),('提前承载','提前整程'),('静置复核','静置整程'),('定心投影','定心整程'),('余隙复证','联试整程')]:
        for f in sorted((z/'新策略'/folder/'整程').glob('A_L*/result.json')):
            if not (f.parent/'manifest.json').exists():continue
            key={'终检版':'','提前整程':'提前验证','静置整程':'静置验证','定心整程':'定心验证','联试整程':'联试验证'}[folder]
            if not (out.parent/key/'地面/整程'/(f.parent.name+'.json')).is_file():continue
            if not (f.parent/'finish/trajectory.csv.policy').is_file():continue
            state=trial(f.parent)
            if state:records.append(dict(label=version,**state))
    for t in ['A_L07','B_L05','B_L07','C_L07']:
        p=z/'记录'/t;u=trial(p)
        if u:records.append(dict(label='原控制',**u))
    for u in records:
        t=u['largest_backward']['ring_body'];q=u['largest_open_reset']
        print(u['label'],u['trial'],len(u['commanded_negative']),round(t['ring_body_deg'],4),
            (t['start'],t['end']),q and round(q['hand_seat_deg'],3),q and round(q['ring_body_deg'],4))
    out.mkdir(exist_ok=True,parents=True)
    (out/'实转与回腕.json').write_text(json.dumps(dict(retrospective=True,code=sha(Path(__file__)),motion=records),
                                            indent=1,ensure_ascii=False,allow_nan=False)+'\n')
if __name__=='__main__':
    assert __debug__;collect(*[Path(s).resolve()for s in sys.argv[1:3]])
