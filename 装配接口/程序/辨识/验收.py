"""Audit a completed case. This is deliberately never a continuation driver."""
from pathlib import Path
import sys,subprocess as sp,os,json,csv,argparse,shutil
from 整程 import read,sha,setup,compare_input,base
import numpy as np
sys.path.append(str(base/'程序'))
from 工作牙统计 import inspect
def save(p,doc):
    p.parent.mkdir(exist_ok=True,parents=True)
    q=p.with_suffix('.tmp');q.write_text(json.dumps(doc,indent=1,ensure_ascii=False,allow_nan=False,default=lambda x:x.tolist())+'\n');q.replace(p)
def run(a):
    project,model,r,out,archive=[getattr(a,k).resolve()for k in ('project','model','run','evidence','archive')]
    name=r.name;meter=r.with_name(name+'-meter');doc=read(meter/'registration.json');u=doc['variant']
    assert name==u+'_L'+doc['code']
    m=read(model/'model_provenance.json')
    if not a.pilot:assert m['registered_L']['unmodified_128_pair_check']and m['registered_L']['active_pairs']==m['metal_pairs']
    assert setup(project,model,u,doc['code'])==doc
    assert compare_input(project,model,r,doc)==read(meter/'paired.json')
    data=archive/name;value=read(r/'result.json');pfx=read(r/'pickup/prefix.json')
    independent=read(meter/'summary.json')
    assert sha(r/'result.json')==independent['evidence_sha']
    assert value['outcome']==independent['outcome']and ('hold'in value or value['outcome'].startswith('STOP_'))
    for p in (out,data):p.mkdir(exist_ok=True,parents=True)
    def execute(script,*arguments):
        sp.run([sys.executable,'-Bu',str(base/'程序'/script),*map(str,arguments)],cwd=base,check=True,
            env={k:v for k,v in os.environ.items()if k not in ['KCG_ORIGINAL','PYTHONPATH','PYTHONHOME','J35_LOG','B4_M2_TRACE']})
    def has(k):return (out/k/(name+'.json')).exists()
    if not (data/'取证.json').exists()or not (data/'手线.json').exists():
        execute('辨识/取证.py',project,model,r,data)
    reg=read(data/'取证.json')
    assert reg['trial_result']==sha(r/'result.json')and reg['model_sha']==sha(model/'model_provenance.json')
    if not has('传感'):execute('L载荷.py',model,r,r.with_suffix('.log'),project/'辨识/控制器','--out',out/'传感')
    if not has('试提'):execute('辨识/试提复核.py',model,r,'--out',out/'试提')
    if not has('峰值指面'):execute('实手/分段指面.py',model,r,'--out',out/'峰值指面')
    if not has('分离'):execute('分离记录.py',model,r,'--out',out/'分离')
    if not has('逐帧指面'):execute('实手/逐帧表面.py',model,r,'--out',out/'逐帧指面')
    if reg['late']and not has('步末反力'):execute('接触守恒.py',r,'--out',out/'步末反力')
    fixture=read(data/'手线.json');assert fixture['记录数']==reg['cable']['frames']
    assert reg['matching_harness'] and reg['matching_settings']and reg['matching_scene']
    hand=read(out/'逐帧指面'/(name+'.json'));peaks=read(out/'峰值指面'/(name+'.json'))
    assert hand['source']==peaks['result']==reg['trial_result'] and hand['steps']==reg['raw_steps']
    contact=read(out/'分离'/(name+'.json'))
    assert contact['result']==hand['source']and not contact.get('FCL_disagreements',0)
    flat=read(out/'传感'/(name+'.json'))
    assert flat['meter']==independent
    full=read(data/'载荷限值.json');normal=[flat['summary'][f'normal_kit_{j}_N']for j in (1,2,3)]
    assert np.allclose(normal,independent['maxima_N'][::-1])and np.allclose(full['全程']['峰N'],reg['kit_peaks_N'])
    line=reg['cable'];tr=read(data/'力矩.json')
    assert tr['总步']==reg['raw_steps']
    motion=read(data/'分段.json');stage=motion['阶段']
    assert stage and stage[0]['首步']==0 and stage[-1]['末步']==reg['raw_steps']
    assert all(x['末步']==y['首步'] for x,y in zip(stage,stage[1:]))
    engaged=reg['late']>0;seal=None
    if engaged:
        m2=r/'finish/m2_steps.f64'
        witness=inspect(name,m2,reg['late']);law=read(out/'步末反力'/(name+'.json'))
        assert law['matching_pressure']and law['matching_steps']and law['thread_source']==witness['thread_sha']
        x=np.memmap(m2,'<f8','r').reshape(-1,18)
        seat=x[:,10];body=x[:,16];thread=x[:,9]
        if m['metal_pairs']==0:assert np.all(x[:,13]==0.)
        seal=dict(thread=witness,peak_shoulder_N=seat.max(),depth_extrema_mm=[body.min(),body.max()],
                  first_thread_depth_mm=body[np.argmax(thread>0.)]if thread.max()>0. else None,
                  gap_pressure_steps=law['open_force_steps'],shoulder_observed=bool(seat.max()>0.),
                  worst_equation_error_N=law['max_pressure_error_N'],relative_impulse_error=law['relative_to_impulse'],
                  positive_friction_J=law['positive_piece_work_J'])
        if 'hold'in value:
            a=value['hold'];assert a['steps']==23040
            window=x[-23040:];f=window[:,10];n0=window[:,9]
            clear=bool(not window[:,11:13].any())
            assert np.allclose([min(f),max(f)],a['stop_normal_sum_N'],rtol=1.e-9,atol=1.e-7)
            assert np.allclose([min(n0),max(n0)],a['thread_normal_sum_N'],rtol=1.e-9,atol=1.e-7)
            assert a['pin_sites_in_loaded_groups_min']==int(window[:,13].min())
            seal.update(hold_steps=len(window),clear=clear,stop_min_N=float(f.min()),thread_min_N=float(n0.min()),
                minimum_pairs=int(window[:,13].min()),seal_min_N=float(window[:,14].min()),seal_max_N=float(window[:,14].max()),
                mechanical_window_only=bool(clear and f.min()>0 and n0.min()>0 and window[:,14].min()>0 and window[:,13].min()==m['metal_pairs']),
                original_contact_window=bool(clear and f.min()>0 and n0.min()>0 and window[:,13].min()==128 and window[:,14].max()>0),
                fully_supported=bool(clear and f.min()>0 and n0.min()>0 and window[:,13].min()==128 and window[:,14].min()>0))
    ok=value['outcome']=='SEATED_AND_LOADED'
    if ok:assert m['metal_pairs']==128 and engaged and seal['original_contact_window']and all(value['checks'].values())
    # Common outcome check uses the actual registered end classifier. A
    # no-pin study is labelled mechanically, never promoted to electrical success.
    yaw=read(r/'start/start.json')if (r/'start/start.json').exists()else {}
    node=read(data/'轨道核验.json')if (data/'轨道核验.json').is_file()else None
    assert (node is not None)==(doc['lab']=='轨道')
    solution=dict(name=name,variant=u,case=doc['case'],lab=doc['lab'],level=doc['quality'],code=doc['code'],
        registration=doc['registration'],model=doc['model'],controller=doc['controller'],mission=doc['sequence'],evaluator=doc['evaluator'],
        receipt=reg,original_grade=read(project/'辨识/运行'/doc['lab']/doc['quality']/doc['case']/'result.json')['outcome'],
        grade=value['outcome'],reason=value.get('reason'),checks=value.get('checks'),passed=ok,
        warnings=flat['summary']['solver_warnings'],outside_tables=flat['summary']['outside'],
        pin_pairs=m['metal_pairs'],lift=pfx['observations'].get('proof_seen'),key_status=yaw.get('log',{}).get('reason'),
        steps=reg['raw_steps'],elapsed=motion['完整秒'],turns=motion['总转段数'],entered_rotation=any(i['阶段']=='正旋'for i in stage),
        forces=full['全程'],including_flange=full.get('含法兰'),normal_N=normal,peak=read(data/'峰值定位.json')['峰值事件']['对连接器合力N'],
        wire=line,hand_cable=fixture,orbit=node,force_check=seal,released=value.get('checks',{}).get('opened_and_withdrawn'),hold=value.get('hold'),
        spatial_upper_mm=hand['max_gap_upper_mm'],spatial_lower_mm=hand['max_gap_lower_mm'],load_frames=hand['active_finger_frames'],
        paired_control=bool(reg['fields_matched']),proxy_disjoint_events=sum(not v['surface_cross']for k in peaks['events']for v in k['objects'].values()),
        records={k:sha(out/k/(name+'.json'))for k in ('峰值指面','逐帧指面','传感','步末反力','分离','试提')if has(k)},
        animation_input=sha(data/'姿态.npz'),stages=sha(data/'分段.json'),script=sha(Path(__file__)))
    for k in ['trajectory.csv.at_*','trajectory.csv.qualification','trajectory.csv.guard','trajectory.csv.reserve','trajectory.csv.sensing','trajectory.csv.allocation']:
        for f in sorted((r/'finish').glob(k)):
            dest=data/'finish'/f.name
            if not dest.exists():shutil.copyfile(f,dest)
            assert sha(f)==sha(dest)
    if (r/'start/carry.npz').is_file():
        for n in ('carry.npz','live.mjb','arm.mjb'):
            target=data/'start'/n;target.parent.mkdir(exist_ok=True,parents=True)
            if not target.exists():shutil.copyfile(r/'start'/n,target)
            assert sha(r/'start'/n)==sha(target)
    for f in ('manifest.json','pickup/depth.npz','pickup/faces.json'):
        if (r/f).is_file()and not(data/f).exists():shutil.copyfile(r/f,data/f)
    save(data/'校验清单.json',{str(f.relative_to(data)):sha(f)for f in sorted(data.rglob('*'))if f.is_file()and f.name!='校验清单.json'})
    solution['retained']=sha(data/'校验清单.json')
    save(out/'整程'/(name+'.json'),solution)
    print('case prepared',name,solution['grade'],solution['reason'],solution['steps'],solution['spatial_upper_mm'],max(solution['forces']['峰N']),flush=True)
if __name__=='__main__':
    if not __debug__:raise SystemExit('use assertions')
    x=argparse.ArgumentParser(description=__doc__)
    for p in ('project','model','run','evidence','archive'):x.add_argument(p,type=Path)
    x.add_argument('--pilot',action='store_true')
    run(x.parse_args())
