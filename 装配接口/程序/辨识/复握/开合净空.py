"""Screen complete opening travel with real measured joint paths, then
check the contact cone at closure with independent four-bar reclosure.
The translated witness is a geometric counterfactual, never a new run.
"""
import json,sys,csv,math
from pathlib import Path
import numpy as np,mujoco as mj
from 承载位置 import load,swept,points,sha,table,read
from 落点筛选 import Geometry
from 接触锥复核 import checked_solver
def screen(case,p,m,tag,turn,dst):
    model=mj.MjModel.from_binary_path(str(case/'start/live.mjb'));d=mj.MjData(model)
    x,n=load(model,d,case);parts=points(model)
    spec=read(m/'model_provenance.json')
    plate=spec['guide_and_flange']['z_mm'][1]
    rows=[r for r in table(p/'trace.csv.forces')if int(r['index'])>=0]
    time=np.memmap(p/'trace.csv.poses','<f8','r').reshape(-1,31)
    fixed=np.memmap(p/'2.f64','<f8','r').reshape(-1,22)
    assert len(time)==len(fixed)==sum(int(r['steps'])for r in rows)
    stamps={};s=0;items=[]
    for q in rows:
        i=int(q['index']);t=s+int(q['steps']);stamps[i]=(s,t)
        if turn-2<=i<=turn+5:
            assert s>=1
            a=time[s-1:t,1:];gap=swept(model,d,x,n,a,plate,parts)
            d2=np.array([15.0114+float((v[21:24]-x)@n)for v in a])
            assert abs(d2[0]-15.0114+float(q['depth0']))<1.e-6
            projected=gap-d2[:,None]
            pressure=fixed[s:t][:,[21,15,9]]
            items.append(dict(action=i,points=len(a),plane_min_mm=gap.min(0).tolist(),at_shoulder_mm=projected.min(0).tolist(),
                          touch_steps=int((pressure.max(1)>0.).sum()),fixed_N=pressure.max(0).tolist()))
        s=t
    pose=time[stamps[turn][0]-1,1:].copy()
    g=Geometry(case,pose);assert np.dot(n,g.axis)<-.999
    low=min(min(a['at_shoulder_mm'])for a in items)
    labels=table(p/'trace.csv.datum');reg=next(v for v in labels if int(v['index'])==turn-3)
    target=float(reg['operating']);spread=float(reg['spread_mm'])
    # Include the accumulated end-of-stroke sweep, not just the closed pose.
    # 0.5 mm = half of nominal axial float. +/-2 deg covers the biggest
    # ambiguous optical mismatch in the saved matched-exposure study.
    uncertainty=.5+spread
    grid=[]
    solver=checked_solver()
    for position in [26.6,26.6-((30.31-15.88)-(31.-20.0279)),20.1]:
        offset=target-position;floor=low+offset-uncertainty
        lower=None;states=[]
        for err in [-uncertainty,0.,uncertainty]:
            g.arm(-offset+err)
            for phase in (-2.,-1.,0.,1.,2.):
                rows0,status=g.finger(float(np.degrees(pose[7])),phase)
                record=dict(inward_error=err,slot_error=phase,status=status)
                states.append(record)
                if rows0:
                    r=solver(rows0,g.axis,26.2,credit=0.,balance=True)
                    if r is None:record['status']='no_solution';continue
                    record.update(bound_Nm=r['corrected_bound_Nm'],moment_Nm=r['ring_Nm'],
                        axial_N=r['axial_N'],finger_N=[a['resultant_N']for a in r['digits']],
                        radial_Nm=[a['radial_torque_Nm']for a in r['digits']],
                        contact_mm=[(3-a[0],float(-a[-1]-.5))for a in rows0])
        success=[q.get('bound_Nm',0.)for q in states]
        k=dict(operating_mm=position,outward_mm=offset,translated_plane_min_mm=floor,positive_translation=floor>0.,
               quantiles_Nm=np.quantile(success,[0.,.25,.5,.75,1.]).tolist(),valid=sum(v>0. for v in success),states=states)
        grid.append(k);print(tag,position,round(floor,4),k['valid'],np.round(k['quantiles_Nm'],3),flush=True)
    result=dict(case=case.name,reference=tag,turn=turn,observations=items,max_approach_error_mm=uncertainty,
        model_sha=sha(m/'model_provenance.json'),source={q:sha(p/q)for q in ['trace.csv.poses','trace.csv.datum','2.f64','trace.csv.forces']},
        script=sha(Path(__file__)),candidates=grid,control=False,measured_pass=False)
    dst.mkdir(exist_ok=True,parents=True)
    (dst/(case.name+'_'+tag+'.json')).write_text(json.dumps(result,ensure_ascii=False,indent=1,allow_nan=False)+'\n')
if __name__=='__main__':
    assert __debug__
    z,dst=map(Path,sys.argv[1:3]);e=z/'新策略/终检版'
    for key in ['复位/TE','片段']:
        name='TE_L09';screen(z/'记录'/name,e/key/name,e/'TE/模型','phase'if key!='片段'else'active',223,dst/'开合净空')
