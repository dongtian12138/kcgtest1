"""Independent audit of the single-movement trial series. The upstream
verifier, physical model, 128-site rule, and trajectories are read-only.
Run identity and deployment settings are separate from historical settings.
"""
from pathlib import Path
import sys,json,types,os,hashlib,csv,math
here=Path(__file__).resolve().parent
from 封版 import TAGS,canonical,read,sha,hashes,setup,ad,origin
from 同参入口 import dirs,common,planner,MODIFIED,EXTERNAL
import 实手核验 as native
import 整程存证 as observe
def input_diffs(a,b):
    out=[]
    for block in set(a)|set(b):
        for name in sorted(set(a[block])|set(b[block])):
            if a[block].get(name)!=b[block].get(name):out.append(block+'.'+name)
    return sorted(out)
def runtime(m,expected):
    # The compiler cache key embeds the absolute directory, so moving an
    # unchanged translation unit can cause a second name for the same ELF.
    # Check every name and every byte. Never modify the registered catalog.
    actual=hashes(m)
    assert set(actual)==set(expected) and all(actual[k]==expected[k]for k in expected if k!='native')
    before=expected['native'];after=actual['native'];aliases={}
    assert all(after.get(k)==u for k,u in before.items())
    for k in sorted(set(after)-set(before)):
        prior=[n for n,h in before.items()if h==after[k] and n.split('-')[0]==k.split('-')[0]]
        assert k.startswith('continuous-')and k.endswith('.so')and len(prior)==1
        assert (m/'bin'/k).read_bytes()==(m/'bin'/prior[0]).read_bytes()
        aliases[k]=prior[0]
    assert set(before.values())==set(after.values())
    return dict(catalog_at_registration=before,current=after,extra_names=aliases,
         exactly_equal_names=not aliases,exactly_equal_binary_contents=True)
def inspect_trial(project,old,m,t,baseline):
    z=old.parents[2]
    d,g,e,out=dirs(z);root=out/'统一登记.json';locked=read(root);tag=t.name
    assert t==e/'整程'/tag and m==e/'A/模型' and locked['version']=='V8'
    assert sha(here/'同参入口.py')==locked['launcher'] and sha(out.parent/'V7/统一登记.json')==locked['parent']
    row=next(r for r in locked['cases']if r['tag']==tag)
    assert tag in TAGS and sha(baseline/'input.json')==row['profile']
    ref=d/'联试整程/A/模型';parent=read(ref.parent/'build.json')
    compiled=runtime(m,locked['v8'])
    assert hashes(ref)==read(out.parent/'V7/统一登记.json')['v7']
    if (t/'finish/request.json').is_file():
        assert read(t/'finish/request.json')['lib']in [h for k,h in compiled['current'].items() if k.startswith('continuous-')]
    trial=read(t/'input.json');base=read(baseline/'input.json');spec=read(m.parent/'build.json')
    assert set(spec['source'])==set(parent['source'])
    assert {k for k,v in spec['source'].items() if parent['source'][k]!=v}==set(MODIFIED)
    assert all((m/k).read_text()==s for k,s in planner(ref).items())
    assert set(spec['source'])-set(trial['source'])=={'model_provenance.json','preset.toml','release35.toml','requirements.txt','run.sh','settings.toml'}
    assert all(trial['source'][k]==spec['source'][k]==sha(m/k)for k in trial['source'])
    for k in ['finish/evaluate.py','inspection.py','main.py','physics/rod.hpp','physics/coupling.hpp','finish/plant.hpp','twin/sensor.py','finish/socket.bin']:
        assert sha(old/k)==sha(m/k)
    assert set(base)==set(trial)and not any(trial[k]for k in ['reuse','branch','from_grasp','parent','entry_only','pickup_only'])
    assert all(trial[k]==base[k]for k in trial if k not in ('settings','source'))
    assert trial['policy']=='L'and trial['sub']==4 and trial['scene']==row['scene']
    cfg=trial['settings'];assert cfg['cell']==row['task']==base['settings']['cell']
    assert canonical({n:cfg[n]for n in ('seek','turn')})==locked['expanded']
    delta=input_diffs(cfg,base['settings'])
    allowed={k+'.'+name for k,x in locked['parameters'].items() for name in x}
    assert set(delta)<=allowed and all(cfg[k][u]==x for k,fields in locked['parameters'].items()for u,x in fields.items())
    p=g/'输入'/(canonical(cfg['cell'])+'.toml');f=g/'输入/控制.toml'
    assert sha(p)==row['toml'] and sha(f)==locked['common_toml'] and p.read_text()==common(f.read_text(),cfg['cell'])
    meter=t.with_name(tag+'-meter')
    reg=read(meter/'registration.json');info=read(out/(tag+'_登记.json'))
    assert reg['study']=='common_controller' and reg['from_tray']and not reg['case_profile_used_for_motion']
    assert reg['build']==info['build']==locked['v8']['build']and reg['work']==locked['launcher']
    assert reg['single_motion']==info['motion']==locked['common_toml']and reg['expanded']==locked['expanded']
    assert reg['study_lock']==info['lock']==sha(root) and reg['changes']==spec['changes']
    assert info['registration']==sha(meter/'registration.json')and reg['evaluator']==trial['source']['finish/evaluate.py']
    assert reg['controller']==trial['source']['finish/continuous.cpp'] and reg['handoff_camera']==trial['source']['finish/光学接口.py']
    assert sha(t/'harness.json')==sha(baseline/'harness.json')==row['wire']
    h=read(t/'harness.json');assert (h['nodes'],h['core_count'],h['bridge_hz'],h['kit_order'])==(33,32,1000,[3,2,1])
    return native.surface(project,old,m,t,baseline)
def inputs(project,old,m,t):
    z=old.parents[2];d,g,e,out=dirs(z)
    info=read(out/'统一登记.json');v,n=t.name.split('_L')
    reg=t.with_name(t.name+'-meter')/'registration.json';ref=setup(project,old,v,n)
    assert read(reg)['original_registration']==ref and ref['lab']=='地面'
    r=project/'辨识/运行'/ref['lab']/ref['quality']/ref['case']
    a=read(t/'input.json');b=read(r/'input.json')
    obs=inspect_trial(project,old,m,t,r)
    # matching_settings applies to this experiment's preregistration.
    # The old per-case recipe is accounted for separately and explicitly.
    legacy_delta=input_diffs(a['settings'],b['settings'])
    doc=dict(ref,controller=sha(m/'control/load_guard.hpp'),sequence=sha(m/'finish/continuous.cpp'),registration=sha(reg))
    paired=dict(tag=t.name,original_input=sha(r/'input.json'),current_input=sha(t/'input.json'),
       harness=sha(t/'harness.json'),registered_harness=sha(r/'harness.json'),matching_scene=True,
       matching_settings=True,settings_basis='V8 preregistration',matching_legacy_settings=not legacy_delta,
       legacy_differences=legacy_delta,matching_original_cell=True,registered_motion=info['expanded'],control_lock=sha(out/'统一登记.json'),
       audit=sha(Path(__file__)),compiled_binaries=runtime(m,info['v8']),matching_harness=True,matching_control=False,original_result=sha(r/'result.json'),
       model=doc['model'],fields=a['scene'],original_hz=[1920,7680],frame_rate=240,driver=doc['sequence'],
       surface_identity=obs,evaluator=doc['evaluator'],registration_kind='regrasp',reuses_L_motion=False)
    return doc,paired
def procedure(fn,**dependencies):
    # Reuse the published reader without edits to its computations.
    # Supply a provenance checker for this new registration instead of
    # claiming that the historical per-trial motion profile was used.
    assert all(k in fn.__globals__ and k in fn.__code__.co_names for k in dependencies)
    return types.FunctionType(fn.__code__,dict(fn.__globals__,**dependencies),name=fn.__name__,argdefs=fn.__defaults__,closure=fn.__closure__)
def run(L,z,version,tag,action):
    assert version=='V8' and tag in TAGS and action in ['verify','evidence','check']
    d,g,e,out=dirs(z);m=e/'A/模型';t=e/'整程'/tag;old=z/'构建/A/模型'
    if action=='check':
        _,s=inputs(L,old,m,t);print(tag,s['legacy_differences'],s['registered_motion']);return
    # Never update the raw outcome or the official score on a verifier failure.
    before=[sha(t/k)for k in ('manifest.json','result.json')]
    if action=='verify':
        procedure(native.verify,validate_trial=inspect_trial)(L,z,e,tag)
    else:
        procedure(observe.evidence,inputs=inputs)(L,z,e,tag,out/'地面')
    assert before==[sha(t/k)for k in ('manifest.json','result.json')]
if __name__=='__main__':
    assert __debug__
    run(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve(),*sys.argv[3:])
