"""Freeze the same pre-existing controller and the same launch path for
all three independent tray starts. The A09 development record remains
immutable. Only output roots change. No playback or host observation
is used as a control input.
"""
from pathlib import Path
import datetime,json,hashlib,sys,os,shutil,subprocess as sp
here=Path(__file__).resolve().parent
ad=here.parents[2];origin=here.parent/'复握'
sys.path[:0]=[str(origin),str(here.parent),str(here.parent/'并行')]
from 整程 import setup,sha,read,write
from 全程复证 import build
from 实手核验 import validate_trial
TAGS=('A_L01','A_L05','A_L09')
RECORD={'A_L01':'静置验证','A_L05':'提前验证','A_L09':'联试验证'}
def link(p,dest):
    p.parent.mkdir(exist_ok=True,parents=True)
    assert dest.exists()
    if not p.exists():p.symlink_to(dest.resolve(),target_is_directory=dest.is_dir())
    assert p.resolve()==dest.resolve()
def unpack(z):
    d=z/'新策略';home=d/'同版地面/V7';e=home/'新策略/联试整程'
    out=ad/'验证/同版地面/V7';raw=home/'隔离输出'
    return d,home,e,out,raw
def canonical(v):
    return hashlib.sha256(json.dumps(v,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
def hashes(m):
    doc=read(m.parent/'build.json')
    assert all(sha(m/k)==s for k,s in doc['source'].items())
    return {'source':canonical(doc['source']),'files':len(doc['source']),'build':sha(m.parent/'build.json'),
       'components':{k:sha(m/k)for k in ['main.py','model_provenance.json','twin/proof.py','twin/sequence.py',
        'control/load_guard.hpp','control/seek.hpp','control/wrench.hpp','finish/continuous.cpp','finish/双侧余隙.py',
        'finish/光学接口.py','finish/schedule.py','finish/plant.hpp','physics/coupling.hpp','physics/rod.hpp',
        'finish/evaluate.py','inspection.py','finish/socket.bin','data/surfaces.npz','twin/sensor.py']},
       'native':{p.name:sha(p)for p in sorted((m/'bin').glob('*'))if p.is_file()and p.suffix in ('.so','.bvh')}}
def register(L,z):
    d,home,e,out,raw=unpack(z)
    out.mkdir(exist_ok=True,parents=True)
    link(home/'构建',z/'构建')
    for name in ('静置整程','定心整程','牵引分配','终检版'):
        link(home/'新策略'/name,d/name)
    link(e/'A',d/'联试整程/A')
    (e/'整程').mkdir(parents=True,exist_ok=True)
    # The frozen runner writes registrations relative to its own location.
    # Mirror that small file only, preserving its bytes and hashes. All
    # imports resolve to the registered project code, not a patched driver.
    runner=raw/'程序/辨识/复握';aux=raw/'验证/换抓'
    runner.mkdir(parents=True,exist_ok=True)
    for p in origin.glob('*.py'):
        if p.name=='全程复证.py':
            if not (runner/p.name).exists():shutil.copy2(p,runner/p.name)
            assert sha(runner/p.name)==sha(p)
        else:link(runner/p.name,p)
    link(runner.parent/'并行',here.parent/'并行')
    for p in here.parent.glob('*.py'):link(runner.parent/p.name,p)
    link(aux/'余隙',ad/'验证/换抓/余隙')
    link(aux/'联试验证',out)
    model=e/'A/模型';old=z/'构建/A/模型'
    spec=build(home/'新策略',model,d/'定心整程/A/模型',out)
    prev=ad/'验证/换抓/联试验证/A_L09_登记.json';ref=read(prev)
    assert sha(model.parent/'build.json')==ref['build']
    assert sha(model/'finish/continuous.cpp')==ref['control']
    assert sha(model/'control/load_guard.hpp')==ref['force']
    assert sha(model/'twin/proof.py')==ref['camera']
    assert sha(model/'finish/evaluate.py')==ref['evaluator']
    assert sha(model/'finish/双侧余隙.py')==ref['veto']
    before=hashes(model)
    rows=[]
    for tag in TAGS:
        record=ad/'验证/换抓'/RECORD[tag]/'地面/整程'/(tag+'.json')
        a=read(record);doc=setup(L,old,'A',tag[-2:])
        assert doc==a['level_data']and a['mechanical_observation']and not a['passed']
        assert doc['lab']=='地面'and doc['quality']=='原条件'and doc['connectors']==0
        baseline=L/'辨识/运行'/doc['lab']/doc['quality']/doc['case']
        inp=read(baseline/'input.json')
        rows.append(dict(tag=tag,case=doc['case'],registration=canonical(doc),scene=inp['scene'],conditions=canonical(inp['settings']),
           profile=sha(baseline/'input.json'),wire=sha(baseline/'harness.json'),wire_contact=sha(baseline/'wire_contact.json'),
           prior=sha(record),prior_policy=a['mission'],prior_force=a['controller'],model=doc['model'],official=doc['evaluator']))
    assert len({r['model']for r in rows})==len({r['official']for r in rows})==1
    reg=dict(algorithm='V7',training='three known development inputs, not held out',require_from_tray=True,no_reuse=True,
        declared_source=sha(Path(__file__)),runner=sha(runner/'全程复证.py'),launch=sha(L/'工具/单次.py'),v7=before,
        hardware_view=sha(ad.parent/'交付件/校正双环境/回放数据/腕座.js'),cases=rows,original=sha(prev),
        scope='A: unpinned J599, empty receptacle on Earth, L cable and instrument profile',
        checks='original L score, independent mechanical observation, 60 seconds with no hand or flange support, force figures separate',
        attempt='one independent fresh invocation for each of the three cases; record every failure including early exits.',
        utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    path=out/'统一登记.json'
    if path.exists():
        assert read(path)==dict(reg,utc=read(path)['utc'])
    else:
        assert not any((e/'整程'/s).exists()for s in TAGS)
        write(path,reg)
    print('locked',before['files'],before['source'],[r['case']for r in rows])
def launch(L,z,tag):
    assert tag in TAGS
    d,home,e,out,raw=unpack(z)
    reg=read(out/'统一登记.json');row=next(x for x in reg['cases']if x['tag']==tag)
    m=e/'A/模型'
    assert reg['declared_source']==sha(Path(__file__))and hashes(m)==reg['v7']
    assert sha(L/'工具/单次.py')==reg['launch']
    runner=raw/'程序/辨识/复握/全程复证.py'
    assert sha(runner)==sha(origin/'全程复证.py')==reg['runner']
    assert not (e/'整程'/tag).exists()and not (out/(tag+'_登记.json')).exists()
    write(e/(tag+'_开始.json'),dict(tag=tag,source=sha(out/'统一登记.json'),controller=reg['v7']['source'],
         utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),free=shutil.disk_usage(e).free))
    sp.run([sys.executable,'-Bu',runner,L,home,tag],check=True)
    assert hashes(m)==reg['v7']
    j=read(out/(tag+'_登记.json'))
    assert j['case']==row['case']and j['build']==reg['v7']['build'] and j['from_tray'] and not j['same_trial_states_used']
    print('sealed',tag,j['build'][:16],flush=True)
if __name__=='__main__':
    assert __debug__
    L,z=map(lambda p:Path(p).resolve(),sys.argv[1:3])
    if sys.argv[3]=='lock':register(L,z)
    else:launch(L,z,sys.argv[3])
