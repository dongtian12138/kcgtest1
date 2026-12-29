"""Summarize an observer trace and compare it to the decimated record. No filtering or clipping."""
from pathlib import Path
import sys,json,csv,hashlib,os
import numpy as np
def digest(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_text())
def summarize(run):
    meter=run.with_name(run.name+'-meter');summary={'trial':run.name,'stages':{}}
    time_last=None;fnames=['plug_normal_N','sleeve_normal_N','one_contact_N','resultant_N','sleeve_torque_Nmm','flange_normal_N']
    allmax=np.zeros(3);total=0
    for i,stage in enumerate(('transfer','entry','finish')):
        p=meter/f'{i}.f64'
        if not p.exists():continue
        arr=np.memmap(p,mode='r',dtype='<f8').reshape(-1,22)
        assert np.isfinite(arr).all()
        t=arr[:,0];dt=arr[:,1]
        steps=len(t);total+=steps
        if time_last is not None:assert abs(t[0]-time_last-dt[0])<1.e-7,(stage,t[0],time_last,dt[0])
        time_last=t[-1]
        assert np.allclose(np.diff(t),dt[1:],atol=1.e-8,rtol=0),(stage,np.diff(t).min(),np.diff(t).max())
        a=arr[:,4:].reshape(steps,3,6)
        assert (a[:,:,0]+1.e-10>=a[:,:,1]).all() and (a[:,:,0]+1.e-10>=a[:,:,2]).all()
        peak=a[:,:,0].max(axis=0)
        allmax=np.maximum(allmax,peak)
        report={'file_sha256':digest(p),'Hz':int(round(1./np.median(dt))),'steps':steps,'from_end_s':float(t[0]),'to_end_s':float(t[-1]),
            'sum_normal_peak_N':float(a[:,:,0].sum(1).max()),'per_finger_normal_peaks_N':peak.tolist(),
            'times_s':t[a[:,:,0].argmax(axis=0)].tolist(),'max_play_mm':float(abs(arr[:,2]).max()),'detail':{}}
        for j,k in enumerate(fnames):
            val=a[:,:,j]
            report['detail'][k]={'max':val.max(0).tolist(),'min':val.min(0).tolist(),'q999':np.percentile(val,99.9,axis=0).tolist()}
        if i==2:
            result=read(run/'result.json')
            raw=run/'finish/trajectory.csv.poses'
            n=raw.stat().st_size//(8*steps)
            assert n in (25,31) and raw.stat().st_size==n*8*steps
            pose=np.memmap(raw,dtype='<f8',mode='r').reshape(-1,n)
            # Ledger t uses the end of an integration step. Instrument is at that same instant.
            report['time_alignment_s']=float(np.max(abs(t-pose[:,0])))
            assert report['time_alignment_s']<1.e-8
            rx=np.genfromtxt(run/'finish/trajectory.csv',delimiter=',',names=True,usecols=('t','finger1','finger2','finger3'))
            idx=np.rint((rx['t']-t[0])/dt[0]).astype(int)
            recorded=np.column_stack([rx['finger'+str(g+1)] for g in range(3)])
            assert np.all((idx>=0)&(idx<steps))
            report['same_frame_peak_abs_error_N']=float(np.max(abs(a[idx,:,0]-recorded)))
            report['decimated_peak_N']=recorded.max(0).tolist()
            report['decimated_samples']=len(idx)
            assert report['same_frame_peak_abs_error_N']<1.e-6
            if "hold" in result:
                last=result['hold']['steps']
                report['release_finger_contact_steps']=int(np.count_nonzero(a[-last:,:,0].sum(1)>0.))
                assert report['release_finger_contact_steps']==result['hold']['hand_contact_steps']
            elif not result.get('outcome','').startswith('STOP_'):
                raise ValueError('missing final release audit')
        summary['stages'][stage]=report
        print(stage,steps,'end_s',round(time_last,3),'peak_N',peak.round(3),flush=True)
    summary['measured_steps']=total;summary['maxima_N']=allmax.tolist()
    exc=meter/'range.csv'
    summary['extrapolated']={k:0 for k in ['leaf_outside','shield_outside','pairing_mismatch']}
    if exc.exists():
        with exc.open()as f:
            for row in csv.DictReader(f):
                for k in summary['extrapolated']:summary['extrapolated'][k]+=int(row[k])
    if (run/'result.json').is_file():
        r=read(run/'result.json')
        summary.update(outcome=r.get('outcome'),simulation_time_s=r.get('simulated_s'),evidence_sha=digest(run/'result.json'))
        if 'steps'in r:assert r['steps']==total
    (meter/'summary.json').write_text(json.dumps(summary,indent=2))
    return summary
if __name__=='__main__':summarize(Path(sys.argv[1]))
