"""Ground regrasp experiment. The new policy has its own registration.
Reuse the L sensor archive routines only after checking all settings, the
original evaluator, the material law and both old and new source digests.
No playback or state from an earlier run is reused for dynamics.
"""
from pathlib import Path
import sys,json,csv,math,os,shutil
import numpy as np
here=Path(__file__).resolve().parent;sys.path[:0]=[str(here.parent),str(here.parent/'并行'),str(here.parents[1])]
from 实手核验 import validate_trial
from 整程 import sha,read,setup
from 同起点 import table,digest
from 止口复算 import assess
from 整段复核 import window
from 取证 import extract,dump
def inputs(project,old,model,trial):
    meter=trial.with_name(trial.name+'-meter')
    v,no=trial.name.split('_L')
    reg=read(meter/'registration.json')
    ref=setup(project,old,v,no);assert ref==reg['original_registration'] and ref['lab']=='地面'
    assert reg['study']=='regrasp' and not reg['part_of_registered_L_score'] and reg['case']==trial.name
    assert reg['work'] in {sha(here/q)for q in ('实手整程.py','地面整程.py','投影整程.py','定心整程.py','全程复证.py')} and reg['build']==sha(model.parent/'build.json')
    assert reg['changes']==read(model.parent/'build.json')['changes']
    assert reg['controller']==sha(model/'finish/continuous.cpp') and reg['handoff_camera']==sha(model/'finish/光学接口.py')
    assert reg['model']==ref['model'] and reg['evaluator']==ref['evaluator']
    baseline=project/'辨识/运行'/ref['lab']/ref['quality']/ref['case']
    geometry=validate_trial(project,old,model,trial,baseline)
    a=read(trial/'input.json');b=read(baseline/'input.json')
    assert a.keys()==b.keys() and a['policy']=='L' and a['sub']==4 and 'iss_'not in a['scene']['mode']
    assert all(a[k]==b[k]for k in a if k!='source')
    assert a['source']['finish/evaluate.py']==b['source']['finish/evaluate.py']==reg['evaluator']
    assert a['source']['finish/continuous.cpp']==reg['controller']!=ref['sequence']
    assert a['source']['control/load_guard.hpp']==reg['changes']['control/load_guard.hpp']!=ref['controller']
    for folder in ('physics','twin','branch','data','challenge'):
        for f in (model/folder).rglob('*'):
            if not f.is_file() or '__pycache__'in f.parts or f.suffix in ('.pyc','.so','.log'):continue
            if f.relative_to(model).as_posix()=='twin/proof.py'and 'twin/proof.py'in reg['changes']:
                from 端面投影 import amend
                expected=amend((old/'twin/proof.py').read_text())
                if 'region' in read(model.parent/'build.json'):
                    from 抓前定位 import center_source
                    expected=center_source(expected)
                    if 'full_reacquire'in read(model.parent/'build.json'):
                        from 两帧法向 import dual
                        assert reg['work']==sha(here/'全程复证.py')
                        assert sha(here/'双侧余隙.py')==reg['changes']['finish/双侧余隙.py']
                        expected=dual(expected)
                    else:assert reg['work']==sha(here/'定心整程.py')
                else:assert reg['work']==sha(here/'投影整程.py')
                assert sha(f)==a['source']['twin/proof.py']==reg['changes']['twin/proof.py']
                assert f.read_text()==expected
            else:assert sha(old/f.relative_to(model))==sha(f),f
    h=read(trial/'harness.json')
    assert (h['nodes'],h['core_count'],h['bridge_hz'],h['kit_order'])==(33,32,1000,[3,2,1])
    doc=dict(ref,controller=sha(model/'control/load_guard.hpp'),sequence=reg['controller'],registration=sha(meter/'registration.json'))
    pair=dict(tag=trial.name,original_input=sha(baseline/'input.json'),current_input=sha(trial/'input.json'),
        harness=sha(trial/'harness.json'),registered_harness=sha(baseline/'harness.json'),matching_scene=True,
        matching_settings=True,matching_harness=True,matching_control=False,original_result=sha(baseline/'result.json'),
        model=doc['model'],fields=a['scene'],original_hz=[1920,7680],frame_rate=240,driver=reg['controller'],
        surface_identity=geometry,evaluator=reg['evaluator'],registration_kind='regrasp',reuses_L_motion=False)
    return doc,pair
def grasp_ledger(ledger,y,hold):
    """Recompute count, duration and quality of ring contact from force
    channels only. The last three seconds overlap the last motion."""
    rows=table(ledger);start=0;hist=[]
    for k in rows:
        i=int(k['index']);n=int(k['steps'])
        if i==-1:
            assert k is rows[-1] and hold and n==23040
            r=y[-n:]
        else:
            r=y[start:start+n];start+=n
        assert n==len(r) and np.max(abs(r[:,1]-1./7680))<1.e-10
        ncontact=(r[:,[17,11,5]]>0.).sum(1)
        count=np.bincount(ncontact,minlength=4)
        item=((r[:,[16,10,4]]>0.).sum(1)>0).sum()
        assert (count[0],sum(count[:2]),sum(count[:3]),item)==tuple(int(k[a]) for a in ('no_ring','under_two','under_three','hand_contact_steps')),(i,count,item)
        hist.append(dict(index=i,kind=int(k['act']),samples=n,with_0_to_3_fingers=count.tolist(),
            finger_ring_steps=(r[:,[17,11,5]]>0.).sum(0).tolist(),hand_item_steps=int(item),
            axial_mm=float(k['depth1'])-float(k['depth0']),sleeve_deg=math.degrees(float(k['spin1'])-float(k['spin0']))))
    assert start==len(y)
    return hist
def all_loads(trial,meter):
    names=[meter/f'{i}.f64'for i in range(3)]
    present=[i for i,p in enumerate(names)if p.is_file()and p.stat().st_size>0]
    assert present and present==list(range(len(present)))
    logs=[np.memmap(names[i],'<f8','r').reshape(-1,22)for i in present]
    f=np.memmap(trial/'digits.f32','<f4','r').reshape(-1,24)
    fixed=np.fromfile(trial/'digits.f32.fixture','<f8').reshape(-1,18)
    assert len(f)==sum(map(len,logs))
    base=0;report=[]
    for i,y in enumerate(logs):
        count=len(y);rate=(1920,1920,7680)[i]
        assert np.max(abs(y[:,1]-1./rate))<1.e-10
        own=(y[:,[16,10,4]]>0.).sum(1)
        net=f[base:base+count,15:].reshape(-1,3,3)[:,::-1].astype(float)
        assert np.max(abs(np.linalg.norm(net,axis=2)-y[:,[19,13,7]]))<2.e-5
        q=fixed[(fixed[:,0]>=base)&(fixed[:,0]<base+count)&(fixed[:,4]>0)]
        normal=np.zeros((count,3));fi=q[:,0].astype(int)-base;finger=2-q[:,3].astype(int)
        np.add.at(normal,(fi,finger),q[:,4]);np.add.at(net,(fi,finger),q[:,15:18])
        assert np.max(abs(normal-y[:,[21,15,9]]))<1.e-6
        net=np.linalg.norm(net,axis=2)
        peak=np.argmax(net,axis=0)
        # Compute exact piecewise-constant window maxima separately by rate.
        # Never substitute a display frame for an integration-step peak.
        w={str(t):window(net,t*rate/7680) for t in (1,10,100)}
        report.append(dict(stage=i,steps=count,rate_Hz=rate,peak_N=net.max(0).tolist(),
          object_count_0_to_3=np.bincount(own,minlength=4).tolist(),phase_step=peak.tolist(),overall_step=(base+peak).tolist(),seconds=y[peak,0].tolist(),mean_peak_N=w,
          fixed_steps=int(np.any(normal>0.,axis=1).sum()),fixed_normal_peak_N=normal.max(0).tolist(),
          object_normal_peak_N=y[:,[16,10,4]].max(0).tolist(),simultaneous_N=net[peak].tolist()))
        base+=count
    return report
def comparison(trial,pilot,model):
    # Pilot and fresh trajectories were generated separately. Comparing
    # suffixes after the run cannot influence the evaluated score.
    meter=trial.with_name(trial.name+'-meter');fin=trial/'finish'
    boot=read(pilot/'receipt.json');offset=boot['station']
    assert boot['case']==trial.name and not boot['scored']
    assert boot['build']==read(meter/'registration.json')['build']==sha(model.parent/'build.json')
    assert any(sha(p)==boot['lib'] for p in model.rglob('continuous-*.so'))
    stages=table(fin/'trajectory.csv.forces')
    start=sum(int(a['steps'])for a in stages if 0<=int(a['index'])<offset)
    pairs=[('thread.f64',fin/'m2_steps.f64',18,1),('2.f64',meter/'2.f64',22,1),
        ('pressure.f64',meter/'pressure.f64',12,1),('bearing.f64',meter/'bearing.f64',9,1)]
    for k,w,s in [('poses',31,1),('mesh',4,1),('guard',78,32),('sensing',14,32)]:
        pairs.append(('trace.csv.'+k,fin/('trajectory.csv.'+k),w,s))
    steps=(fin/'m2_steps.f64').stat().st_size//144
    result=dict(start=start,turn=offset,steps=steps-start,channels={})
    for name,p,w,stride in pairs:
        count=steps//stride-start//stride
        lead=p.stat().st_size//(w*8)-steps//stride
        assert p.stat().st_size%(8*w)==0
        if name=='bearing.f64':
            early=sum((meter/(str(k)+'.f64')).stat().st_size//176 for k in (0,1))
            assert lead in (0,early)
        else:assert lead==0,name
        old=pilot/name
        assert old.stat().st_size%(8*w)==0
        h=digest(p,lead+start//stride,count,w)
        result['channels'][name]=dict(rows=count,offset=lead+start//stride,sha=h,reference=sha(old),same=h==sha(old))
    result['all_equal']=all(v['same']for v in result['channels'].values())
    return result
def evidence(project,z,e,tag,out):
    v,no=tag.split('_L');old=z/'构建'/v/'模型';model=e/v/'模型'
    r=e/'整程'/tag;meter=r.with_name(tag+'-meter');dest=e/'存证'/tag
    doc,paired=inputs(project,old,model,r)
    s=read(r/'result.json');check=read(meter/'summary.json')
    assert check['evidence_sha']==sha(r/'result.json') and s['outcome']==check['outcome']
    receipt=read(meter/'checked.json')
    assert receipt['environment']==paired['surface_identity'] and receipt['original_result']==sha(r/'result.json')
    assert receipt['audit_code']==sha(here/'实手核验.py') and receipt['external_verification']==sha(meter/'independent.log')
    assert receipt['outcome']==s['outcome'] and receipt['summary']==sha(meter/'summary.json')
    for ix,stage in enumerate(('transfer','entry','finish')):
        stream=meter/f'{ix}.f64'
        if stage in check['stages']:assert sha(stream)==check['stages'][stage]['file_sha256']
        else:assert not stream.exists() or stream.stat().st_size==0
    signal=dest/'取证.json'
    if signal.exists():
        cache=read(signal)
        assert cache['trial_manifest']==sha(r/'manifest.json') and cache['script']==sha(here.parent/'取证.py')
        for f0 in ('harness.json','wire_contact.json','result.json','input.json','分段.json','手线.json','姿态.npz','载荷限值.json','峰值定位.json'):
            assert (dest/f0).is_file(),f0
    else:extract(project,model,r,dest,False,doc,paired)
    reg=read(dest/'取证.json');assert reg['trial_result']==sha(r/'result.json') and not reg['matching_control']
    assert reg['registered']==doc['registration'] and reg['model_sha']==doc['model']
    assert reg['matching_scene'] and reg['matching_settings'] and reg['matching_harness']
    peaks=read(dest/'载荷限值.json');motions=read(dest/'分段.json');f=read(dest/'手线.json')
    assert reg['raw_steps']==motions['总步']==check['measured_steps']
    assert reg['cable']['frames']==f['记录数']
    assert not any(check['extrapolated'].values())
    hold=None;witness=None;num=doc['connectors']
    native_ok=receipt['native_rc']==receipt['metrics_rc']==0
    contacts=r/'cable_hand.f64';assert contacts.stat().st_size%320==0
    cable_rows=contacts.stat().st_size//320
    cable_check=dict(events=cable_rows,sha=sha(contacts),geometric_overlaps=f['交叠记录数'],
                     counted_in_fingertip_vectors=False)
    fin=r/'finish';pose=r/'start/start.json'
    if (fin/'m2_steps.f64').is_file():
        x=np.memmap(fin/'m2_steps.f64','<f8','r').reshape(-1,18)
        assert len(x)==reg['late']
        if not num:assert np.max(abs(x[:,13]))==0
    if 'hold'in s:
        hold=assess(r,meter,True)
        assert s['hold']['steps']==hold['samples']==23040
        assert min(s['hold']['stop_normal_sum_N'])==hold['min_stop_N'] or abs(min(s['hold']['stop_normal_sum_N'])-hold['min_stop_N'])<1.e-7
        assert hold['pin_range'][0]==int(s['hold']['pin_sites_in_loaded_groups_min'])
        assert hold['unchanged_evaluation']==s['outcome']
        witness=dict(stop_min_N=hold['min_stop_N'],thread_min_N=hold['min_thread_N'],seal_min_N=hold['min_seal_N'],
            minimum_pairs=hold['pin_range'][0],window=hold)
    checks=s.get('checks',{})
    mech=bool(native_ok and cable_rows==0 and hold and hold['observation']and checks and all(t for k,t in checks.items()if k!='pins_and_threads_retained')
        and hold['pin_range']==[num,num] and f['交叠记录数']==0)
    load=all_loads(r,meter)
    steps=sum(k['steps']for k in load);assert steps==reg['raw_steps']
    phys=read(r/'clearance.json') if (r/'clearance.json').exists()else None
    result=dict(name=tag,variant=v,case=doc['case'],lab=doc['lab'],level=doc['quality'],code=no,
        registration=doc['registration'],model=doc['model'],controller=doc['controller'],mission=doc['sequence'],evaluator=doc['evaluator'],
        receipt=reg,grade=s['outcome'],reason=s.get('reason'),checks=checks,passed=bool(native_ok and s['outcome']=='SEATED_AND_LOADED'),native_ok=native_ok,native_rc=receipt['native_rc'],
        mechanical_observation=mech,cable_ledger=cable_check,original_evaluator_unchanged=True,unchanged_L_controller=False,part_of_registered_L_score=False,
        assumptions='simulation only',level_data=read(meter/'registration.json')['original_registration'],
        steps=steps,elapsed=motions['完整秒'],turns=motions['总转段数'],pin_pairs=num,forces=peaks['全程'],
        including_flange=peaks.get('含法兰'),simultaneous=load,hand_cable=f,wire=reg['cable'],clearance=phys,
        alarms=read(dest/'报警.json') if (dest/'报警.json').exists()else[],
        key=read(pose)['log']['reason']if pose.exists()else None,hold=s.get('hold'),force_check=witness,
        animation_input=sha(dest/'姿态.npz'),stages=sha(dest/'分段.json'),script=sha(Path(__file__)))
    if 'twin/proof.py' in read(meter/'registration.json')['changes']:
        result['axial_dispersion']=sha(model/'twin/proof.py')
    if reg['late']>0:
        y=np.memmap(meter/'2.f64','<f8','r').reshape(-1,22)
        result['ring_ledger']=grasp_ledger(fin/'trajectory.csv.forces',y,bool(hold))
    for k in ['regrasp','qualification','reserve','events','forces','datum','preload','transfer_state','departure','pair','gap','shoulder']:
        file=fin/('trajectory.csv.'+k)
        if file.exists():
            rows=table(file)
            if k!='forces':result[k]=rows
            result[k+'_sha']=sha(file)
            saved=dest/'finish'/file.name;saved.parent.mkdir(exist_ok=True,parents=True)
            if not saved.exists():shutil.copyfile(file,saved)
            assert sha(saved)==sha(file)
    if result.get('regrasp'):
        current={q['turn']:q['current']for q in result['qualification']}
        assert all(current[q['turn']]==q['original']for q in result['regrasp'])
        proof_rows=[q for q in result['regrasp']if q['release']=='1']
        initial=[q for q in result['regrasp']if q['original']=='1'and q['repeat']=='0']
        if 'gap'in result:
            from 复证票据 import trace
            trail=trace(result['regrasp'],result['gap'])
            assert bool(trail['permitted'])==bool(proof_rows)
            result['witness_epochs']=trail
            if trail['canceled_at']is not None:
                initial=[r0 for r0 in initial if int(r0['open'])>trail['canceled_at']]
        if hold:
            assert len(proof_rows)==1
            last_turn=int(proof_rows[0]['turn'])
            swapped=[r0 for r0 in result.get('pair',[]) if int(r0['turn'])==last_turn and r0['opposite']=='1']
            if swapped:
                from 复探前读数 import band
                assert len(swapped)==1 and not initial and read(model.parent/'build.json')['pair_source']==sha(here/'静置复核.py')
                last,=swapped
                assert last['permission']==last['prior_work']==last['work']==last['ok']=='1' and last['regular']=='0'
                assert proof_rows[0]['original']=='1'
                prev,=[s0 for s0 in result['pair']if int(s0['turn'])==last_turn-15]
                assert prev['permission']==prev['ok']=='0'and prev['work']=='1'
                samples=np.memmap(fin/'trajectory.csv.guard','<f8','r').reshape(-1,78)
                assert sha(fin/'trajectory.csv.pair')==read(r/'manifest.json')['finish/trajectory.csv.pair']
                for i0 in [last_turn-15,last_turn]:
                    after,=[v0 for v0 in result['qualification'] if int(v0['turn'])==i0]
                    began,=[v0 for v0 in result['preload'] if int(v0['turn'])==i0]
                    before,=[v0 for v0 in result['pair'] if int(v0['turn'])==i0]
                    assert all(after[k]=='1'for k in ('condition','eligible','above_work'))
                    assert all(began[k]=='1'for k in ('transfer','stable','quiet','observable','armed'))and began['pause']=='0'
                    assert all(after[k]=='0'for k in ('ambiguous','stop','pressure_test'))
                    assert not any(int(v0['event'])>0 and i0-3<=int(v0['index'])<=i0+5 for v0 in result['events'])
                    w=samples[samples[:,1]==i0+1][-24:]
                    assert len(w)==24 and np.all(w[:,2]==0.)and np.all(np.diff(w[:,0])==32.)
                    fixed_est=band((w[:,16:19].mean(0),float(began['bridge_band_Nm'])))
                    assert abs(fixed_est-float(after['balanced_capacity']))<1.e-9 and abs(float(before['stationary'])-fixed_est)<1.e-9
                    assert fixed_est>=.55
                result['witness_order']='measured_work_then_work_and_acceptance'
            else:
                assert len(initial)==1 and last_turn==int(initial[0]['turn'])+15
                result['witness_order']='acceptance_then_measured_work'
            assert all(proof_rows[0][k]=='1'for k in ('valid','balanced','work','views','repeat'))
            assert proof_rows[0]['ambiguous']=='0'
            cameras=meter/'camera';image=cameras/'optics.jsonl'
            assert image.exists()
            snaps=[json.loads(line)for line in image.read_text().splitlines()if line.strip()]
            view=proof_rows[0];idx=int(view['open'])
            snap=snaps[-1]
            pair=out.parent/'光学'/(tag+'_full.json');audit=read(pair)
            assert audit['case']==tag and audit['active']and audit['kind']=='full'
            assert audit['decision']==view and audit['compatible']and audit['driver_log']==sha(image)
            assert audit['snapshot']==sha(cameras/f'exposure_{idx}.npz') and snap['read']==idx
            assert audit['code']==sha(here/'图像复核.py')and audit['matcher']==sha(here/'开手光学.py')
            assert len(snaps)==len(audit['exposures'])
            for shot,review in zip(snaps,audit['exposures'],strict=True):
                assert review['read']==shot['read']==int(review['decision']['open'])
                assert review['clock']==shot['clock']and review['decision']in result['regrasp']
                assert review['compatible']==shot['compatible']==(review['decision']['views']=='1')
                assert review['snapshot']==sha(cameras/('exposure_'+str(shot['read'])+'.npz'))
            assert len(result['departure'])==1 and result['departure'][0]['observed']=='CLEAR'
            assert int(result['departure'][0]['packets'])==720
            result['cameras']=dict(report=sha(pair),output=sha(image),exposure=audit['snapshot'])
            for path in [image]+[cameras/('exposure_'+str(x['read'])+'.npz')for x in snaps]:
                saved=dest/'camera'/path.name;saved.parent.mkdir(exist_ok=True,parents=True)
                if not saved.exists():shutil.copyfile(path,saved)
                assert sha(saved)==sha(path)
            hand=table(fin/'trajectory.csv')
            start=next(i for i in hand if int(i['index'])==idx)
            result['actual_retreat_mm']=float(hand[-1]['hand_z'])-float(start['hand_z'])
            assert result['actual_retreat_mm']>0
    elif hold:raise AssertionError('missing regrasp record')
    if result['passed']:assert num==128 and all(checks.values())
    if not num:assert not result['passed']
    if (e/'片段'/tag/'receipt.json').is_file()and hold:
        result['post_hoc_suffix']=comparison(r,e/'片段'/tag,model)
    for f0 in ('manifest.json','pickup/depth.npz','pickup/faces.json','start/carry.npz','start/live.mjb','start/arm.mjb'):
        path=r/f0
        if not path.exists():continue
        dest1=dest/f0;dest1.parent.mkdir(exist_ok=True,parents=True)
        if not dest1.exists():shutil.copyfile(path,dest1)
        assert sha(dest1)==sha(path)
    dump(dest/'校验清单.json',{str(f.relative_to(dest)):sha(f)for f in sorted(dest.rglob('*'))if f.is_file()and f.name!='校验清单.json'})
    result['retained']=sha(dest/'校验清单.json')
    dump(out/'整程'/(tag+'.json'),result)
    print(tag,s['outcome'],mech,checks,[k['peak_N']for k in load],hold and hold['min_stop_N'],flush=True)
if __name__=='__main__':
    assert __debug__
    project,z,e,tag,out=sys.argv[1:6];evidence(Path(project).resolve(),Path(z).resolve(),Path(e).resolve(),tag,Path(out).resolve())
