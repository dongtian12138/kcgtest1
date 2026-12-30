"""Read post-solve metal diagnostics. Every integrated finish step is matched
to its original time and to its independent group pressure reading. No drive input.
"""
from pathlib import Path
import argparse,json,csv,numpy as np,hashlib

def sha(p):
    with p.open('rb')as h:return hashlib.file_digest(h,'sha256').hexdigest()
def read(p):return json.loads(p.read_text())
def collect(trial,destination):
    meter=trial.with_name(trial.name+'-meter')
    doc=read(meter/'summary.json')
    if 'finish'not in doc['stages']:return
    n=doc['stages']['finish']['steps'];hz=doc['stages']['finish']['Hz']
    if not n:return
    p=np.memmap(meter/'pressure.f64','<f8','r').reshape(-1,12)
    thread_trace=meter/'m2_steps.f64'
    if not thread_trace.is_file() and read(trial/'input.json').get('policy')=='L':
        # The articulated hand runner includes this original trace in its
        # own signed trial folder instead of the external observer folder.
        thread_trace=trial/'finish/m2_steps.f64'
    m=np.memmap(thread_trace,'<f8','r').reshape(-1,18)
    c=np.memmap(meter/'2.f64','<f8','r').reshape(-1,22)
    assert len(p)==len(m)==len(c)==n and np.isfinite(p).all()
    if not np.array_equal(c[:,0],p[:,0]):raise ValueError('pressure timestamps')
    if not np.allclose(p[:,1],m[:,9]+m[:,10],atol=1.e-8,rtol=1.e-10):raise ValueError('metal sum disagreement')
    assert np.array_equal(m[:,0],m[:,1]) and np.array_equal(m[:,0],m[:,2])
    r=read(trial/'result.json');assert doc['evidence_sha']==sha(trial/'result.json')
    totals=p.sum(axis=0);mx=p.max(axis=0)
    def stamp(col):
        j=int(np.argmax(p[:,col]));return dict(step=j,t_s=p[j,0],metal_sum_N=p[j,1],thread_N=m[j,9],shoulder_N=m[j,10],
           pressure_error_N=p[j,2],projected_clear_N=p[j,3],projected_max_gap_um=1000*p[j,4],cone_error_N=p[j,5],
           body_depth_mm=m[j,16],normal_per_finger_N=c[j,[4,10,16]].tolist(),last_update_N=p[j,8],work_J=p[j,6])
    report=dict(case=trial.name,outcome=r['outcome'],status_source_sha=doc['evidence_sha'],pressure_source=sha(meter/'pressure.f64'),
       thread_source=sha(thread_trace),steps=n,hz=hz,matching_pressure=True,matching_steps=True,
       expected_impulse_Ns=totals[1]/hz,integrated_abs_error_Ns=totals[2]/hz,relative_to_impulse=totals[2]/max(1.e-20,totals[1]),
       max_pressure_error_N=mx[2],abs_mean_pressure_error_N=totals[2]/n,
       max_force_at_open_N=mx[3],largest_predicted_clearance_um=mx[4]*1000,
       open_impulse_fraction=totals[3]/max(1.e-20,totals[1]),open_force_steps=int((p[:,3]>0).sum()),
       positive_approach_sum_Ns=totals[11]/hz,minimum_pressure_N=float(min(p[:,10])),
       largest_cone_excess_N=mx[5],friction_work_J=totals[6],positive_piece_work_J=totals[9],
       correction_calls_mean=totals[7]/n,correction_calls_max=int(mx[7]),delta_last_max_N=mx[8],
       worst_error=stamp(2),worst_open=stamp(3),highest_pressure=stamp(1),peak_cone_excess=stamp(5))
    destination.mkdir(parents=True,exist_ok=True)
    (destination/(trial.name+'.json')).write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False,default=lambda v:v.item())+'\n')
    print(trial.name,n,report['relative_to_impulse'],report['max_pressure_error_N'],report['max_force_at_open_N'],report['positive_piece_work_J'])
    return report
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('trial',type=Path);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();collect(a.trial.resolve(),a.out)
