"""Audit an independently adapted L hand/arm run. L uses kit order 3,2,1 and
its own per-step vector stream. Preserve early stops and both ID conventions.
"""
from pathlib import Path
import os,sys,json,hashlib,csv,argparse
import numpy as np
from 峰值 import read,digest
base=Path(__file__).resolve().parents[1]
def audit(build,run,log,source,report):
    info=read(build/'model_provenance.json');b=read(run/'input.json');harness=read(run/'harness.json')
    r=read(run/'result.json')
    assert info['source_nq']==30 and info['control_unchanged']and info['metal_pairs']==(128 if info['target']in ('C','TE')else 0)
    assert harness['kit_order']==[3,2,1] and harness['mechanical_positions']==128 and b['policy']=='L'
    assert harness['core_count'] in (32,128)
    fixtures=['finish/continuous.cpp','finish/schedule.py','finish/evaluate.py','main.py']
    h={k:digest(build/k)for k in fixtures}
    assert all(h[k]==digest(source/k)for k in fixtures)
    if (source.parent/'源码.json').is_file():
        files=read(source.parent/'源码.json')['完整源码']
        assert all(files[k]==h[k]for k in fixtures)
    logtext=log.read_text(errors='replace')
    assert r['outcome']in logtext and ('hold'in r or r['outcome'].startswith('STOP_'))
    meter=run.with_name(run.name+'-meter');a=read(meter/'summary.json')
    assert a['outcome']==r['outcome'] and a['evidence_sha']==digest(run/'result.json')
    n=a['measured_steps']
    k=np.memmap(run/'digits.f32',dtype='<f4',mode='r').reshape(-1,24)
    assert len(k)==n
    diffs=[];offset=0;mn=np.zeros(3);mv=np.zeros(3)
    for j,v in enumerate(a['stages'].values()):
        assert digest(meter/f'{j}.f64')==v['file_sha256']
        data=np.memmap(meter/f'{j}.f64',dtype='<f8',mode='r').reshape(-1,22)
        assert len(data)==v['steps']
        for i in range(0,len(data),16384):
            sub=data[i:i+16384,4:].reshape(-1,3,6)
            sample=k[offset+i:offset+i+len(sub)]
            N=sample[:,:3].astype(float)
            F=np.linalg.norm(sample[:,15:].reshape(-1,3,3).astype(float),axis=2)
            diffs.append([np.max(abs(sub[:,:,0]-N)),np.max(abs(sub[:,:,3]-F))])
            mn=np.maximum(mn,N.max(0));mv=np.maximum(mv,F.max(0))
        offset+=len(data)
    assert offset==n
    error=np.max(diffs,axis=0)
    assert max(error)<2.e-5,error
    f=run/'finish/trajectory.csv';end={}
    if f.is_file():
        names=f.open().readline().strip().split(',')
        keys=['t','item_z','nut_z','play','clip_positions','stop_normal','thread_normal','leaf_active']
        keys=[x for x in keys if x in names]
        table=np.loadtxt(f,delimiter=',',skiprows=1,usecols=[names.index(k)for k in keys],ndmin=2)
        end=dict(zip(keys,table[-1]))
    hold=r.get('hold',{})
    s=dict(run=run.name,program=source.parent.name,part=info['target'],cores=harness['core_count'],status=r['outcome'],
       reason=r.get('reason','|'.join(k for k,v in r.get('checks',{}).items()if not v)),
       measured=n,simulated_s=a['stages'][list(a['stages'])[-1]]['to_end_s'],plate_version=info['version'],withdrawn=r.get('checks',{}).get('opened_and_withdrawn'),
       final_logged_body_mm=-end['item_z']if end else None,final_logged_clips=int(end['clip_positions'])if 'clip_positions'in end else None,
       hold_seconds=hold.get('duration_s'),held_pairs=hold.get('pin_sites_in_loaded_groups_min'),hold_min_stop_N=hold.get('stop_normal_sum_N',[None])[0],
       solver_warnings=logtext.lower().count('warning'),outside=sum(a['extrapolated'].values()))
    for j in range(3):
        s['normal_kit_%d_N'%(j+1)]=mn[2-j]
        s['resultant_kit_%d_N'%(j+1)]=mv[2-j]
    assert abs(max(mn)-max(a['maxima_N']))<1.e-5
    note=dict(summary=s,source_sha256=h,raw_order='f1 f2 f3',summary_order='kit 1 to 3 (f3 f2 f1)',harness=harness,
       input_sha256=digest(run/'input.json'),finger_data_sha256=digest(run/'digits.f32'),
       command_config=b['scene'],model_configuration_sha256=info['definition_sha256'],
       last_sample=end,all_steps_max_normal_error_N=error[0],all_steps_max_resultant_error_N=error[1],meter=a)
    report.mkdir(parents=True,exist_ok=True)
    (report/(run.name+'.json')).write_text(json.dumps(note,indent=2,ensure_ascii=False,allow_nan=False))
    rows=[x['summary']for p in sorted(report.glob('*.json')) if 'raw_order'in (x:=read(p))]
    with (report/'按实手编号.csv').open('w',encoding='utf-8-sig')as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
    print(run.name,s['status'],'peak N',mn[::-1].round(3),'norm',mv[::-1].round(3),'errors',error,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ['build','run','log','source']:p.add_argument(name,type=Path)
    p.add_argument('--out',type=Path,default=base/'验证/L')
    a=p.parse_args();audit(a.build,a.run,a.log,a.source,a.out)
