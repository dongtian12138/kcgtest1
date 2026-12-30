"""Bind STEP distances computed during preflight to identical archived
poses in a second controlled run. Do not copy or combine trajectory scores."""
from pathlib import Path
import argparse,os,sys,json,numpy as np
from 整程 import read,sha
def run(ref,dst,s,t,a,b):
    peer=read(dst/'独立批次'/(s.name+'.json'));tag=peer['trial']
    assert tag==s.name==t.name
    doc=read(ref/'实物几何'/(tag+'.json'));q=read(dst/'整程'/(tag+'.json'))
    assert doc['model']==peer['models'][0] and q['model']==peer['models'][1]
    assert doc['evidence']==q['receipt']['trial_result']==peer['result_sha']
    for n in ['data/grasp.xml','data/surfaces.npz','data/kit.json','finish/socket.bin','control/load_guard.hpp','finish/continuous.cpp']:
        assert sha(a/n)==sha(b/n)
    z=s/'finish/trajectory.csv.poses';w=t/'finish/trajectory.csv.poses'
    assert sha(z)==sha(w)==peer['identical']['finish/trajectory.csv.poses']
    assert sha(s/'start/live.mjb')==sha(t/'start/live.mjb')==peer['identical']['start/live.mjb']
    fpath=t.with_name(tag+'-meter')/'2.f64'
    assert sha(fpath)==peer['observer_streams']['2.f64']
    load=np.memmap(fpath,'<f8','r').reshape(-1,22)
    pts=np.memmap(w,'<f8','r').reshape(-1,31)
    a0=read(dst/'合力面'/(tag+'.json'));a1=read(dst/'峰值指面'/(tag+'.json'))
    for row in doc['rows']:
        h=row['kit'];i=row['step'];u=load[i]
        assert row['time_s']==u[0]==pts[i,0]and u[4+6*(3-h)]==row['normal_N']and u[7+6*(3-h)]==row['resultant_N']
        if row['label']in ('resultant','normal'):
            series=a0 if row['label']=='resultant'else a1
            phase=next(g for g in series['events']if g['phase']=='finish'and g['kit']==h)
            assert phase['tick']==i and phase['peak_N']==row[row['label']+'_N']
        assert row['registration_delta']<1.e-6
    summary=dict(case=tag,preflight=doc['model'],registered=q['model'],result=q['receipt']['trial_result'],
        source_check=sha(dst/'独立批次'/(tag+'.json')),source_distances=sha(ref/'实物几何'/(tag+'.json')),
        shared_kinematics=sha(w),same_sensor_stream=sha(fpath),rows=doc['rows'],
        matched_model_geometry=True,related_only_by_identical_states=True,program=sha(Path(__file__)))
    out=dst/'实体接触';out.mkdir(exist_ok=True,parents=True)
    (out/(tag+'.json')).write_text(json.dumps(summary,indent=1,ensure_ascii=False,allow_nan=False)+'\n')
    print(tag,len(doc['rows']),max(x['minimum_mm']for x in doc['rows']))
if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('old','actual','prior_run','current_run','prior_model','current_model'):p.add_argument(k,type=Path)
    a=p.parse_args();run(a.old,a.actual,a.prior_run,a.current_run,a.prior_model,a.current_model)
