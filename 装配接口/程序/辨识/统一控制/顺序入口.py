"""Lock one deployable variant independently of task IDs. Each process owns
its whole tray-to-release trajectory. No restart flags. A calibration issue,
a control stop or the absence of pins is never masked by the launcher."""
from pathlib import Path
import sys,os,datetime,subprocess as sp,shutil,hashlib
from 封版 import ad,read,write,sha,canonical,hashes,setup,TAGS
from 同参入口 import common
from 顺序复证 import motion
from 轴向可见性 import improve
from 后段核查 import after_clearance
here=Path(__file__).resolve().parent
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def paths(z,v):
    d=z/'新策略';u=d/'同版地面';area=u/v
    return u,area,area/'新策略/联试整程',ad/'验证/同版地面'/v
def policy(m):
    # The motion factory takes only controller source. No cases or results.
    return {'finish/continuous.cpp':motion((m/'finish/continuous.cpp').read_text()),
        'finish/cable_view.py':improve((m/'finish/cable_view.py').read_text())}
def metadata():
    return {k:sha(here/k) for k in ('顺序入口.py','顺序复证.py','重新复握.py','轴向可见性.py','同参入口.py','封版.py')}
def clean_env():
    a=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',MALLOC_ARENA_MAX='2')
    for k in list(a):
        if k in ('PYTHONPATH','PYTHONHOME','PYTHONOPTIMIZE','KCG_ORIGINAL','F_ORBIT_LEDGER') or k.startswith('J35_'):del a[k]
    return a
def identity(z,v):
    u,g,e,o=paths(z,v);reg=read(o/'统一登记.json');m=e/'A/模型';parent=u/'V8/新策略/联试整程/A/模型'
    assert reg['parent']==sha(o.parent/'V8/统一登记.json') and reg['order']==sha(o.parent/'追加顺序.json')
    assert reg['version']==v and reg['generator']==metadata()and hashes(m)==reg['candidate']
    spec=read(m.parent/'build.json');src=read(parent.parent/'build.json');delta=policy(parent)
    assert all((m/n).read_text()==s for n,s in delta.items())
    assert set(src['source'])==set(spec['source'])
    assert {n for n in spec['source'] if src['source'][n]!=spec['source'][n]}==set(delta)
    assert reg['common_toml']==sha(g/'输入/控制.toml')
    assert sha(g/'输入/控制.toml')==sha(u/'V8/输入/控制.toml')
    return reg
def make(L,z,v):
    assert v=='V9';u,g,e,o=paths(z,v);root=o/'统一登记.json'
    if root.exists():identity(z,v);return
    p=o.parent/'V8/统一登记.json';b=read(p);orig=u/'V8/新策略/联试整程/A/模型';m=e/'A/模型'
    after_clearance(orig,b['v8'])
    inputdir=g/'输入';inputdir.mkdir(exist_ok=True,parents=True);o.mkdir(exist_ok=True,parents=True)
    (e/'整程').mkdir(exist_ok=True,parents=True)
    fields=policy(orig);assert shutil.disk_usage(u).free>306*2**30
    if not m.exists():
        shutil.copytree(orig,m,ignore=shutil.ignore_patterns('bin','__pycache__','*.pyc','*.log'))
        (m/'bin').mkdir()
        for pattern in ('*.bvh','prefix-*.so','entry-*.so','replay-*'):
            for file in (orig/'bin').glob(pattern):shutil.copyfile(file,m/'bin'/file.name);shutil.copymode(file,m/'bin'/file.name)
        spec=read(orig.parent/'build.json')
        for n,text in fields.items():
            (m/n).write_text(text);spec['source'][n]=spec['changes'][n]=sha(m/n)
        spec.update(candidate_parent=b['v8']['build'],candidate_inputs=metadata())
        write(m.parent/'build.json',spec)
    assert all((m/n).read_text()==s for n,s in fields.items())
    assert read(m.parent/'build.json')['candidate_inputs']==metadata()
    # Compile in the final path so that catalog identity includes every late
    # unit as well as the two early controller units. No original binaries changed.
    boot="""import sys
sys.path.insert(0,'finish')
from native import build
from twin.build import compile_unit
from physics.build_surface import prepare
from pathlib import Path
for stage in ['prefix','entry']:print(compile_unit(stage).name,flush=True)
for stage in ['continuous','early','spans']:print(build(stage).name,flush=True)
print(prepare(Path('.').resolve()).name,flush=True)
"""
    sp.run([sys.executable,'-Bu','-c',boot],cwd=m,env=clean_env(),check=True)
    frozen=hashes(m)
    assert len(frozen['native'])==6
    for k,h in frozen['native'].items():
        if not k.startswith('continuous-'):assert h in set(b['v8']['native'].values()),k
    base=read(o.parent/'V8/实参.json')
    conf=base['data'][0]['controller'];assert conf==b['expanded']and base['profiles']==base['plans']==1
    cfg=read(o.parent/'V8/动作参数'/(conf+'.json'))
    (o/'动作参数').mkdir(exist_ok=True)
    keys=o/'动作参数'/(conf+'.json')
    if not keys.exists():write(keys,cfg)
    assert canonical(read(keys))==conf
    shared=u/'V8/输入/控制.toml';assert sha(shared)==b['common_toml']
    shutil.copy2(shared,inputdir/shared.name)
    extra=o.parent/'追加顺序.json';next_cases=read(extra)['order'];jobs=[]
    for tag in [*TAGS,*(t['tag']for t in next_cases)]:
        info=setup(L,z/'构建/A/模型','A',tag[-2:])
        assert info['lab']=='地面'and info['quality']=='原条件'
        f=L/'辨识/运行'/info['lab']/info['quality']/info['case']
        a=read(f/'input.json');c=a['settings']['cell'];key=canonical(c)
        row=dict(tag=tag,case=info['case'],registration=canonical(info),profile=sha(f/'input.json'),wire=sha(f/'harness.json'),
           external_conditions=sha(f/'wire_contact.json'),task=c,scene=a['scene'],cell_key=key,extra=tag not in TAGS)
        if tag in TAGS:
            reference=next(x for x in b['cases']if x['tag']==tag)
            assert all(row[n]==reference[n]for n in ('tag','case','registration','profile','task','scene','wire'))
        else:
            ref=next(x for x in next_cases if x['tag']==tag)
            assert row['case']==ref['key']and row['profile']==ref['input']and row['task']==ref['cell']
        path=inputdir/(key+'.toml');content=common(shared.read_text(),c)
        if not path.exists():path.write_text(content)
        assert path.read_text()==content
        jobs.append(dict(row,toml=sha(path)))
    assert not list((e/'整程').iterdir())
    doc=dict(version=v,parent=sha(p),order=sha(extra),generator=metadata(),cases=jobs,candidate=frozen,expanded=conf,
        common_toml=sha(shared),parameters=b['parameters'],actions=base['data'][0]['plan']['actions'],
        extra_policy='Only once all three primary cases have passed withdrawal and the verified 60-second observation.',
        external_fields=b['external_fields'],changes=sorted(fields),registered=now(),
        requirement='One independent tray trial per input. Same runtime, full plan, sensor and physical code. No controller based on case or ground-truth state. Verify three seconds and the post-release 60 seconds separately. Original L result retained.')
    write(root,doc);identity(z,v)
    print('registered',sha(root),frozen['source'],conf)
def additional(o):
    for t in TAGS:
        f=o/'地面/整程'/(t+'.json');a=read(f);h=read(o/'地面/离手保持'/(t+'.json'))
        assert a['native_ok']and a['mechanical_observation']and h['observed']and h['rows']==460800
        assert h['evidence']==a['receipt']['trial_result'] and all(w['matched']for w in h['streams'].values())
def launch(L,z,v,tag):
    s=identity(z,v);u,g,e,o=paths(z,v);m=e/'A/模型';old=z/'构建/A/模型'
    row,=[x for x in s['cases']if x['tag']==tag]
    if row['extra']:additional(o)
    info=setup(L,old,'A',tag[-2:]);assert canonical(info)==row['registration']
    baseline=L/'辨识/运行'/info['lab']/info['quality']/info['case']
    assert row['profile']==sha(baseline/'input.json')
    task=read(baseline/'input.json');case=read(L/'baseline.json')['cases'][info['case']]
    assert case['id']==task['scene']['id']and task['scene']['mode']=='earth_'+case['supply']+'_dress'
    assert task['scene']['condition']=='standard'and task['sub']==4
    preset=g/'输入'/(canonical(row['task'])+'.toml')
    assert sha(preset)==row['toml']and preset.read_text()==common((g/'输入/控制.toml').read_text(),task['settings']['cell'])
    path=e/'整程'/tag;meter=path.with_name(tag+'-meter');reg=o/(tag+'_登记.json')
    assert not(path.exists()or meter.exists()or reg.exists())
    assert shutil.disk_usage(u).free>306*2**30
    meter.mkdir();(meter/'camera').mkdir();source=read(m.parent/'build.json')
    item=dict(original_registration=info,case=tag,model=sha(m/'model_provenance.json'),build=sha(m.parent/'build.json'),changes=source['changes'],
        controller=sha(m/'finish/continuous.cpp'),evaluator=sha(m/'finish/evaluate.py'),handoff_camera=sha(m/'finish/光学接口.py'),
        work=sha(Path(__file__)),study='sequential_proof',part_of_registered_L_score=False,study_lock=sha(o/'统一登记.json'),
        single_motion=s['common_toml'],external_task=row['task'],external_profile=sha(preset),expanded=s['expanded'],from_tray=True,
        case_profile_used_for_motion=False)
    write(meter/'registration.json',item)
    write(reg,dict(tag=tag,case=info['case'],from_tray=True,stamp=now(),registration=sha(meter/'registration.json'),
            build=item['build'],profile=sha(preset),motion=item['single_motion'],task=item['external_task'],lock=item['study_lock']))
    env=clean_env();env.update(J35_LOG=str(meter),J35_BEARING_LOG=str(meter/'bearing.f64'),J35_CAMERA_LOG=str(meter/'camera'),
                       J35_REPLAY_DISPLAY=str(ad.parent/'交付件/校正双环境/回放数据'))
    cmd=[sys.executable,'-Bu',m/'main.py','--policy','L','--condition','standard','--settings',preset,'--id',str(case['id']),
         '--supply',case['supply'],'--sub','4','--out',path,'--layout','assist','--cores','32']
    print('from tray',v,tag,info['case'],s['expanded'],flush=True)
    with path.with_suffix('.log').open('x')as h:sp.run(cmd,env=env,cwd=m,stdout=h,stderr=sp.STDOUT,check=True)
    assert identity(z,v)==s and (path/'manifest.json').exists()
    result=read(path/'input.json')
    assert all(result[k]==task[k] for k in task if k not in ('source','settings'))
    assert result['settings']['cell']==row['task'] and canonical({k:result['settings'][k]for k in ('seek','turn')})==s['expanded']
    print('finished',tag,read(path/'result.json')['outcome'])
if __name__=='__main__':
    assert __debug__
    L,z=map(lambda x:Path(x).resolve(),sys.argv[1:3]);v,cmd=sys.argv[3:5]
    if cmd=='lock':make(L,z,v)
    else:launch(L,z,v,cmd)
