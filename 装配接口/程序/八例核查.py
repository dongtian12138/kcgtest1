"""Paired validation of a replacement connector using eight frozen B4 inputs.
No alternative success test is used. The source is never patched at runtime.
If passed, --reference points to the pre-existing B4/M2 7680 Hz archive.
"""
import os,sys,argparse,shutil,hashlib,json,csv,subprocess as sp
from pathlib import Path
from 峰值 import digest,read,summarize
from 整程证据 import check
program=Path(__file__).resolve().parent
cases=['1693_uniform','1864_uniform','1867_uniform_preset','2034_edge','2037_local','2042_edge','2042_local','2043_local']
def settings(case):
    i,label,*s=case.split('_')
    return int(i),label,'preset.toml'if s else'settings.toml'
def compare_source(reference,build):
    old=Path(reference).resolve()/'运行'
    sys.path[:0]=[str(build),str(build/'finish')]
    import main
    specs=[];archive={}
    for k in cases:
        i,label,profile=settings(k)
        rdir=old/k
        u=read(rdir/'input.json');r=read(rdir/'result.json')
        assert u['scene']==dict(id=i,mode='earth_'+label+'_dress',condition='standard',rule='sweep')
        assert u['sub']==4 and not any(u[x]for x in ('branch','entry_only','pickup_only','reuse','from_grasp','parent'))
        assert main.plan(build/profile)[0]==u['settings'],k
        src={f:h for f,h in u['source'].items()if f.startswith(('control/','branch/','challenge/'))or f in ('finish/continuous.cpp','finish/schedule.py','finish/evaluate.py')}
        for f,h in src.items():
            assert digest(build/f)==h,f
        assert 'finish/evaluate.py'in src and 'finish/continuous.cpp'in src
        rec=dict(case=k,profile=profile,scene=u['scene'],sub=u['sub'],input_sha256=digest(rdir/'input.json'),profile_sha256=digest(build/profile),
                 M2_end_status=r['outcome'],M2_end_mm=r.get('final_depth_mm'),M2_min_stop_N=r.get('hold',{}).get('stop_normal_sum_N',[None])[0],
                 M2_result_sha256=digest(rdir/'result.json'),unchanged_controller_files=len(src))
        specs.append(rec);archive[k]=u
    return specs,archive
def process(build,trial,log,case,folder,old):
    inp=read(trial/'input.json')
    assert inp['scene']==old['scene']and inp['settings']==old['settings']and inp['sub']==old['sub']
    r=read(trial/'result.json')
    m=read(build/'model_provenance.json')
    assert m['metal_pairs']==128 and m['control_unchanged']
    dest=folder/case
    dest.mkdir(parents=True,exist_ok=True)
    probe=trial.with_name(trial.name+'-meter')
    if not (probe/'summary.json').is_file():summarize(trial)
    a=read(probe/'summary.json')
    if 'hold'in r:
        s=check(build,trial,log,dest)
        # No mandatory electrically active contacts are inferred from a visual mark.
        rec=dict(case=case,key=trial.name,model=m['target'],outcome=r['outcome'],reason=s['failed'],
                 depth_mm=s['end_mm'],gap_mm=s['end_to_nominal_metal_mm'],net_deg=s['net_deg'],handoff_mm=s['handoff_mm'],
                 hold_min_stop_N=s['hold_min_shoulder_N'],hold_loaded_pairs=s['held_min_pairs'],withdrawn=s['withdrawn'],
                 covered_projection_mm=s['hold_min_axial_band_cover_mm'],warnings=s['warnings'])
    else:
        text=log.read_text(errors='replace')
        assert r['outcome'].startswith('STOP_') and r['outcome'] in text
        assert a['evidence_sha']==digest(trial/'result.json')
        rec=dict(case=case,key=trial.name,model=m['target'],outcome=r['outcome'],reason=r.get('reason'),
              depth_mm=None,gap_mm=None,net_deg=None,handoff_mm=None,hold_min_stop_N=None,hold_loaded_pairs=None,
              withdrawn=None,covered_projection_mm=None,warnings=text.lower().count('warning'))
        (dest/'终止.json').write_text(json.dumps(dict(load=a,result=r),ensure_ascii=False,indent=2))
    rec.update(raw_steps=a['measured_steps'],extrapolation=sum(a['extrapolated'].values()),file_sha256=a['evidence_sha'])
    for i in range(3):
        rec['normal_%d_N'%(i+1)]=a['maxima_N'][i]
        rec['resultant_%d_N'%(i+1)]=max(k['detail']['resultant_N']['max'][i]for k in a['stages'].values())
    (dest/'原判.json').write_text(json.dumps(rec,ensure_ascii=False,indent=2))
    return rec
def launch(args):
    build=args.build.resolve();meta=read(build/'model_provenance.json');tag=meta['target']
    assert meta['source_nq']==24 and tag in ('C','TE')
    assert not list((build/'control').glob('*.reject'))
    dest=args.dest.resolve();dest.mkdir(parents=True,exist_ok=True)
    if dest.is_relative_to(build):raise ValueError('keep the trial outside the simulator')
    if args.report is None:
        parent=program.parent/'验证'
        if 'guide_envelope'in meta:parent=parent/'导向'
        elif 'separation'in meta:parent=parent/'分离'
        elif 'metal_sliding'in meta:parent=parent/('压力' if meta['metal_sliding']['corrector_iterations']==64 else '滑动')
        elif 'incident_support'in meta:parent=parent/'跨界'
        elif 'observed_turn'in meta:parent=parent/'三次'
        elif 'thread_witness'in meta:parent=parent/'逐牙'
        elif 'blade_history'in meta or 'tangential'in meta.get('valley',''):parent=parent/'静摩擦'
        elif 'drift'in meta.get('valley',''):parent=parent/'低漂移'
        elif 'valley'in meta:parent=parent/'双面'
        args.report=parent/'八例'
    folder=args.report.resolve()/tag
    folder.mkdir(parents=True,exist_ok=True)
    specs,original=compare_source(args.reference,build)
    (folder/'原始输入核查.json').write_text(json.dumps(specs,indent=2,ensure_ascii=False))
    print('matched',tag,len(specs),'profile and source checks',specs[0]['unchanged_controller_files'],flush=True)
    if args.only_check:return
    for case in args.cases:
        i,label,profile=settings(case)
        trial=dest/(tag+'_'+case);log=dest/(tag+'_'+case+'.log')
        if args.reuse_2042 and case=='2042_local':
            trial=args.reuse_2042.resolve();log=args.log_2042.resolve()
        else:
            if trial.exists()or log.exists():raise FileExistsError(trial)
            if shutil.disk_usage(dest).free<314*2**30:raise RuntimeError('protecting 300 GiB of available space')
            print('run',case,tag,flush=True)
            with log.open('x')as out:
                sp.run([sys.executable,'-Bu',str(program/'地面.py'),str(build),str(trial),'--settings',str(build/profile),
                        '--id',str(i),'--sub','4','--supply',label,'--args','--condition','standard'],stdout=out,stderr=sp.STDOUT,check=True)
        row=process(build,trial,log,case,folder,original[case])
        print('outcome',case,row['outcome'],row['depth_mm'],row['reason'],flush=True)
        rows=[read(folder/k/'原判.json')for k in cases if (folder/k/'原判.json').exists()]
        with (folder/'原判.csv').open('w',encoding='utf-8-sig')as fp:
            w=csv.DictWriter(fp,fieldnames=list(row),lineterminator='\n');w.writeheader();w.writerows(rows)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('build',type=Path);p.add_argument('reference',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('--report',type=Path,help='override the version-specific evidence folder')
    p.add_argument('--only-check',action='store_true')
    p.add_argument('--cases',nargs='+',choices=cases,default=cases)
    p.add_argument('--reuse-2042',type=Path);p.add_argument('--log-2042',type=Path)
    launch(p.parse_args())
