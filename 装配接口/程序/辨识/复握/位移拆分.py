"""All axial changes use a common socket-axis convention, positive toward
mating. Never substitute ideal lead travel for observed insertion. The old
coaxial spring jig and the L robot write opposite internal play signs.
"""
from pathlib import Path
import numpy as np,pandas as pd,csv,json,sys,hashlib,os
from 整段复核 import sha,read,table
def measures(nut,core,free):
    vals=[float(u)for u in (nut,core,free)]
    if not np.isfinite(vals).all():raise ValueError('incomplete record')
    if abs(nut-core-free)>1.e-7:raise ValueError('axis closure error')
    return dict(ring_socket_mm=vals[0],body_socket_mm=vals[1],ring_body_axial_mm=vals[2])
def jig(root,dest):
    f=root/'回拧与轴向拉力.csv';g=root/'相同角度对照.csv'
    frame=pd.read_csv(f);pairs=pd.read_csv(g)
    rows=[]
    for r in frame.itertuples():
        assert r.hz in (64000,128000) and r.model in ('A','B')
        if r.support!='unloaded'or r.pull_N!=20:continue
        a=measures(r.nut_toward_socket_mm,r.body_toward_socket_mm,r.initial_play_mm-r.final_play_mm)
        t=7.62*r.actual_return_deg/360
        rows.append(dict(case=r.model,hz=r.hz,initial_reference_deg=r.loosen_input_deg,actual_initial_deg=r.position_deg,return_reference_deg=r.return_input_deg,
                  actual_return_deg=r.actual_return_deg,theory_mm=t,residual_to_ideal_mm=a['ring_socket_mm']-t,**a))
    pulls=[]
    for r in pairs.itertuples():
        if r.mode!='unloaded':continue
        for load in (1,5,10,15,20):
            get=lambda k:getattr(r,f'pull{load}N_'+k)
            # Source reports displacement in the pulling direction.
            v=measures(-get('nut_mm'),-get('body_mm'),-get('play_delta_mm'))
            pulls.append(dict(case=r.model,hz=r.hz,history=r.case,from_tight_deg=r.angle_before_pull,
                    return_deg=r.back_angle_deg,pull_N=load,rotation_during_pull_deg=get('angle_deg'),**v))
    assert len(rows)==36 and len(pulls)==40
    return dict(bench='S3 coaxial; no robot or harness',ref={f.name:sha(f),g.name:sha(g)},direction='positive toward socket',returns=rows,pulls=pulls)
def arm(p):
    trial=p/'finish/trajectory.csv';force=p/'finish/trajectory.csv.forces'
    if not trial.is_file()or not force.is_file():return None
    manifest=read(p/'manifest.json')
    assert sha(trial)==manifest['finish/trajectory.csv'] and sha(force)==manifest['finish/trajectory.csv.forces']
    cols=['index','t','act','item_z','nut_z','play','spin','nut_angle','item_angle','hand_angle']
    frame=pd.read_csv(trial,usecols=cols)
    doc=[];ref=table(force);previous=0
    if not len(frame):return None
    # Use unwrapped angles within each phase so real turn changes are local.
    # Keep the effective play projected onto the socket axis and the axial
    # slider coordinate as distinct quantities in the presence of tilt.
    for idx,w in frame.groupby('index',sort=False):
        if int(w.act.iloc[0])!=6:continue
        row=next(r for r in ref if int(r['index'])==idx)
        w0,w1=w.iloc[0],w.iloc[-1]
        assert abs(w1.t-float(row['t1']))<1.e-6
        delta=lambda s:float(w1[s]-w0[s])
        rot=lambda s:float(np.rad2deg(np.diff(np.unwrap(w[s].values)).sum()))
        z=measures(-delta('nut_z'),-delta('item_z'),delta('item_z')-delta('nut_z'))
        shell=-rot('item_angle');nut=rot('nut_angle');joint=rot('spin');palm=-rot('hand_angle')
        s=1 if palm>0 else -1 if palm<0 else 0
        projection=abs(w.item_z-w.nut_z-w.play)
        doc.append(dict(action=int(idx),start_s=float(w0.t),end_s=float(w1.t),samples=len(w),change=bool(s and previous and s!=previous),
            hand_socket_deg=palm,ring_socket_deg=nut,body_socket_deg=shell,ring_body_deg=joint,
            closure_deg=nut-shell-joint,play_local_mm=delta('play'),max_projected_play_difference_mm=float(projection.max()),
            equivalent_lead_mm=nut*7.62/360,**z))
        if s:previous=s
    if not doc:return None
    return dict(case=p.name,raw=sha(trial),ledger=sha(force),earlier_result=sha(p/'result.json'),outcome=read(p/'result.json')['outcome'],segments=doc)
def run(z,dest,x):
    dest.mkdir(exist_ok=True,parents=True)
    records=[]
    for folder in sorted((z/'记录').glob('*_L*')):
        if not folder.is_dir():continue
        q=arm(folder)
        if q:records.append(q)
    r=jig(x,dest);r.update(version=sha(Path(__file__)),arm=records,control_use=False)
    (dest/'换向分解.json').write_text(json.dumps(r,indent=1,ensure_ascii=False,allow_nan=False)+'\n')
    for k in ('returns','pulls','arm'):
        data=r[k]if k!='arm'else [dict(case=c['case'],**q)for c in r[k]for q in c['segments']]
        with (dest/(k+'.csv')).open('w')as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator='\n');w.writeheader();w.writerows(data)
    print(len(records),len(data),sum(q['change'] for q in data),max(abs(x['closure_deg'])for x in data))
if __name__=='__main__':
    assert __debug__;run(*[Path(f).resolve()for f in sys.argv[1:4]])
