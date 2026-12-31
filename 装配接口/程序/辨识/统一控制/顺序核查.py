"""Source, trajectory and observer provenance for the sequential controller.
The original executable and score remain untouched. Only the independent
reader of the old two-order ledger uses the new ordered-clock adapter."""
import sys,inspect,os,hashlib
from pathlib import Path
from 顺序入口 import ad,sha,read,setup,paths,identity,policy,canonical
from 顺序实参 import collect
from 同参核查 import native,observe,procedure,input_diffs
from 顺序票据 import trace
from 比对实参 import write
here=Path(__file__).resolve().parent
def inspect_case(project,old,m,t,ref):
    z=old.parents[2];v=t.parents[3].name
    U,g,e,o=paths(z,v);tag=t.name;s=identity(z,v)
    assert t==e/'整程'/tag and m==e/'A/模型'
    r=read(t.with_name(tag+'-meter')/'registration.json');parent=read(old/'model_provenance.json')
    d=setup(project,old,'A',tag[-2:])
    assert r['original_registration']==d and d['connectors']==0 and d['lab']=='地面'
    b=read(ref/'input.json');a=read(t/'input.json')
    row,=[q for q in s['cases']if q['tag']==tag]
    assert row['profile']==sha(ref/'input.json')and row['case']==d['case']
    assert set(a)==set(b)and all(a[k]==b[k]for k in a if k not in ('settings','source'))
    assert a['settings']['cell']==b['settings']['cell']==row['task']
    assert canonical({k:a['settings'][k]for k in ['seek','turn']})==s['expanded']
    allowed={k+'.'+name for k,x in s['parameters'].items()for name in x}
    assert set(input_diffs(a['settings'],b['settings']))<=allowed
    assert not any(a[k]for k in ('parent','reuse','branch','from_grasp','entry_only','pickup_only'))
    assert r['case']==tag and r['study_lock']==sha(o/'统一登记.json')
    assert r['build']==sha(m.parent/'build.json') and r['from_tray']and not r['case_profile_used_for_motion']
    assert r['external_profile']==sha(g/'输入'/(row['cell_key']+'.toml'))==row['toml']
    assert r['work']==sha(here/'顺序入口.py')and r['controller']==sha(m/'finish/continuous.cpp')
    assert r['evaluator']==sha(m/'finish/evaluate.py')==d['evaluator']
    assert r['model']==sha(m/'model_provenance.json')==d['model']
    assert read(m/'model_provenance.json')==parent
    assert a['policy']=='L'and a['sub']==4 and all(sha(m/k)==h for k,h in a['source'].items())
    for k in ('finish/evaluate.py','inspection.py','main.py','physics/rod.hpp','physics/coupling.hpp','finish/plant.hpp','twin/sensor.py','finish/socket.bin'):
        assert sha(old/k)==a['source'][k]==sha(m/k)
    assert sha(t/'harness.json')==sha(ref/'harness.json')==row['wire']
    h=read(t/'harness.json');assert (h['nodes'],h['core_count'],h['bridge_hz'],h['kit_order'])==(33,32,1000,[3,2,1])
    if (t/'finish/request.json').exists():
        q=read(t/'finish/request.json')
        assert [q['lib']]==[h for k,h in s['candidate']['native'].items()if k.startswith('continuous-')]
        assert canonical(q['actions'])==s['actions']
    return native.surface(project,old,m,t,ref)
def inputs(project,old,m,t):
    z=old.parents[2];v=t.parents[3].name
    U,g,e,o=paths(z,v);tag=t.name;s=read(o/'统一登记.json')
    d=setup(project,old,'A',tag[-2:]);ref=project/'辨识/运行'/d['lab']/d['quality']/d['case']
    surface=inspect_case(project,old,m,t,ref)
    r=t.with_name(tag+'-meter')/'registration.json'
    doc=dict(d,controller=sha(m/'control/load_guard.hpp'),sequence=sha(m/'finish/continuous.cpp'),registration=sha(r))
    a=read(t/'input.json');diff=input_diffs(a['settings'],read(ref/'input.json')['settings'])
    pair=dict(tag=tag,current_input=sha(t/'input.json'),original_input=sha(ref/'input.json'),harness=sha(t/'harness.json'),
        registered_harness=sha(ref/'harness.json'),matching_scene=True,matching_settings=True,matching_original_cell=True,
        settings_basis=v+' preregistration',matching_legacy_settings=not diff,legacy_differences=diff,
        registered_motion=s['expanded'],control_lock=sha(o/'统一登记.json'),audit=sha(Path(__file__)),
        matching_harness=True,matching_control=False,original_result=sha(ref/'result.json'),model=doc['model'],
        fields=a['scene'],original_hz=[1920,7680],frame_rate=240,driver=doc['sequence'],surface_identity=surface,
        evaluator=doc['evaluator'],registration_kind='ordered',reuses_L_motion=False)
    return doc,pair
def adapter():
    # The command evidence has one admissible order for the newer version.
    # No force computation or success rule is replaced by this check.
    src=inspect.getsource(observe.evidence);old='from 复证票据 import trace'
    assert src.count(old)==1
    code=src.replace(old,'from 顺序票据 import trace')
    # 'ok' is a force vote only. A rejected picture cannot start a pair.
    # Mirror the C++ scheduling predicate before validating the two IDs.
    token="initial=[q for q in result['regrasp']if q['original']=='1'and q['repeat']=='0']"
    assert code.count(token)==1
    code=code.replace(token,token[:-1]+" and q['views']!='0']")
    requirement="assert len(initial)==1 and last_turn==int(initial[0]['turn'])+15"
    assert code.count(requirement)==1
    code=code.replace(requirement,requirement+" and int(initial[0]['open'])==trail['permitted']['first'] and int(proof_rows[0]['open'])==trail['permitted']['second']")
    key="script=sha(Path(__file__))"
    assert code.count(key)==1
    code=code.replace(key,"script=reader_source,base_reader=sha(Path(__file__)),ordered_reader=order_source")
    env=dict(observe.evidence.__globals__,inputs=inputs,reader_source=sha(Path(__file__)),order_source=sha(here/'顺序票据.py'))
    exec(compile(code,'ordered evidence adapter','exec'),env)
    return env['evidence']
def run(L,z,v,tag,op):
    U,g,e,o=paths(z,v);m=e/'A/模型';t=e/'整程'/tag;old=z/'构建/A/模型'
    if op=='check':
        doc,pair=inputs(L,old,m,t);print(v,tag,pair['registered_motion'],pair['legacy_differences']);return
    assert op in ('verify','evidence')
    before=[sha(t/k)for k in ('manifest.json','result.json')]
    if op=='verify':procedure(native.verify,validate_trial=inspect_case)(L,z,e,tag)
    else:
        adapter()(L,z,e,tag,o/'地面')
        rec=read(o/'地面/整程'/(tag+'.json'))
        if rec.get('regrasp'):
            ledger=trace(rec['regrasp'],rec['gap']);assert rec['witness_epochs']==ledger
            assert all(p['opposite']=='0' for p in rec['pair'])
            if ledger['permitted']:
                z0=ledger['permitted'];assert z0['second']==z0['first']+15
                assert not ledger['canceled_at'] or z0['first']>ledger['canceled_at']
        assert rec['grade']==read(t/'result.json')['outcome']and not rec['passed']
    assert before==[sha(t/k)for k in ('manifest.json','result.json')]
if __name__=='__main__':assert __debug__;run(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve(),*sys.argv[3:])
