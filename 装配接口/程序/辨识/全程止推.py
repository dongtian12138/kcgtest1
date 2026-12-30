"""Every bearing pressure row, including the approach and pick-up.
The mechanical decision in result.json is never changed by this audit.
"""
from pathlib import Path
import json,sys,os,hashlib,argparse,csv,math
from 整程 import read,sha
import numpy as np
def verify(r,model,out):
    m=r.with_name(r.name+'-meter')
    z=read(model/'model_provenance.json');d=read(m/'summary.json')
    assert z['axial_bearing']['resolve']and z['registered_L']['policy']=='L'
    assert d['evidence_sha']==sha(r/'result.json') and sha(model/'model_provenance.json')==read(m/'registration.json')['model']
    f=m/'bearing.f64';b=np.memmap(f,'<f8','r').reshape(-1,9)
    report=dict(name=r.name,source=sha(r/'result.json'),input=sha(r/'input.json'),
          solver=sha(model/'physics/coupling.hpp'),contact=sha(model/'finish/plant.hpp'),
          code=sha(Path(__file__)),model=sha(model/'model_provenance.json'),trace=sha(f),stages={},records=len(b))
    files=[(i,s)for i,s in enumerate(['transfer','entry','finish'])if s in d['stages']]
    start=0;indices=[]
    param=r/'pickup/parameters.json'
    manifest=read(r/'manifest.json')
    assert sha(param)==manifest['pickup/parameters.json']
    previous=float(read(param)['play'])
    assert math.isfinite(previous)
    report.update(start_play_mm=previous,initial_sha=sha(param),sensor_stage_rows=True)
    # The last C++ output is the pressure of a dim=1 contact that
    # closes without tangential response. In the corrected law all four
    # contacts have dim=3. Infer actual closure from the play sensors.

    for idx,s in files:
        y=d['stages'][s];sig=m/(str(idx)+'.f64');assert sha(sig)==y['file_sha256']
        sensor=np.memmap(sig,'<f8','r').reshape(-1,22);n=len(sensor)
        assert n==y['steps'];a=b[start:start+n]
        assert len(a)==n and np.all(np.isfinite(a))
        clock=np.abs(a[:,0]-sensor[:,0]);assert np.max(clock)<1.e-7 and np.max(abs(a[:,1]-sensor[:,1]))<1.e-10,(s,n,clock[:3],clock[-3:])
        assert np.all(a[:,4]+2.e-9>=abs(a[:,2]-a[:,3]))and np.all(a[:,3]>=0.)
        extreme=int(np.argmax(a[:,4]));op=int(np.argmax(a[:,6]))
        indices.extend([start,start+n-1,start+extreme,start+op,start+int(np.argmax(a[:,2])),start+int(np.argmax(a[:,8]))])
        assert np.isfinite(sensor[:,2]).all()
        play=sensor[:,2]
        error=float(np.max(abs(80000.*np.maximum(0.,np.abs(play)-.5)-a[:,3])))
        assert error<1.e-6,(s,error)
        # Two opposing faces, with two load points each. A step
        # crossing the complete clearance would be a new contact too.
        face=(play>.5).astype(np.int8)-(play<-.5).astype(np.int8)
        prev=np.empty_like(face);prev[0]=int(previous>.5)-int(previous<-.5)
        prev[1:]=face[:-1];previous=float(play[-1])
        closure=(face!=0)&(prev!=face)
        hit=np.flatnonzero(closure)
        if len(hit):
            indices.extend([start+int(hit[0]),start+int(hit[np.argmax(a[hit,2])])])
        if s=='finish':
            pos=np.memmap(r/'finish/trajectory.csv.poses','<f8','r').reshape(-1,31)
            assert len(pos)==n and sha(r/'finish/trajectory.csv.poses')==read(r/'manifest.json')['finish/trajectory.csv.poses']
            for block in range(0,n,32768):
                X=pos[block:block+32768];u=a[block:block+32768]
                assert np.max(abs(X[:,0]-u[:,0]))<2.e-7
                assert np.max(abs(80000*np.maximum(0.,abs(X[:,29])-.5)-u[:,3]))<1.e-6
        report['stages'][s]=dict(hz=y['Hz'],steps=n,max_clock_error_s=clock.max(),
          peak_force_N=a[:,2].max(),peak_sum_absolute_error_N=a[:,4].max(),mean_sum_absolute_error_N=a[:,4].mean(),
          max_air_N=a[:,5].max(),maximum_force_at_clear_gap_N=a[:,6].max(),max_friction_excess_N=a[:,7].max(),
          frictionless_first_touch_max_N=a[:,8].max(),frictionless_first_touch_count=int((a[:,8]>0.).sum()),
          new_contact_first_step_max_N=float(a[hit,2].max())if len(hit)else 0.,
          new_contact_first_step_count=int(len(hit)),new_contact_first_step_positive_force_count=int(np.sum(a[hit,2]>0.)),
          new_contact_first_step_max_error_N=float(a[hit,4].max())if len(hit)else 0.,
          plus_face_closing_count=int(np.sum(face[hit]>0)),minus_face_closing_count=int(np.sum(face[hit]<0)),
          play_pressure_max_error_N=error,begin_face=int(prev[0]),end_face=int(face[-1]),
          new_contact_first_step_zero=int(hit[0])if len(hit)else None,
          force_in_clear_gap_steps=int(np.count_nonzero(a[:,6]>1.e-5)),step_at_worst=extreme,
          excess_0p01N_count=int((a[:,4]>.01).sum()))
        start+=n
    assert start==len(b)==d['measured_steps']
    output=out/'全程止推';output.mkdir(parents=True,exist_ok=True)
    peaks=output/(r.name+'.csv');ix=np.unique(indices)
    np.savetxt(peaks,np.column_stack([ix,b[ix]]),delimiter=',',comments='',fmt='%.15g',
       header='row,t,dt,contact_N,elastic_N,L1_error_N,air_N,air_above_tolerance_N,cone_excess_N,frictionless_first_touch_N')
    report['samples']=sha(peaks);report['pressure_high_N']=float(max(x['peak_sum_absolute_error_N']for x in report['stages'].values()))
    report['clear_gap_steps']=sum(x['force_in_clear_gap_steps']for x in report['stages'].values())
    report['clear_gap_mm']=1.e-7;report['clear_force_N']=1.e-5;report['rescored']=False
    dst=output/(r.name+'.json');tmp=dst.with_suffix('.part')
    tmp.write_text(json.dumps(report,allow_nan=False,ensure_ascii=False,indent=1)+'\n');tmp.replace(dst)
    print(r.name,start,report['pressure_high_N'],report['clear_gap_steps'],flush=True)
if __name__=='__main__':
    if not __debug__:raise SystemExit('checks required')
    a=argparse.ArgumentParser(description=__doc__)
    for n in ['trial','model','dest']:a.add_argument(n,type=Path)
    d=a.parse_args();verify(d.trial.resolve(),d.model.resolve(),d.dest.resolve())
