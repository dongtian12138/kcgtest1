"""Register a common controller after the short test, then launch each
fresh tray start using the unchanged L scene, action and safety inputs."""
from 支点 import *
import datetime,difflib,subprocess as sp,re
from 封版 import hashes
from 同参核查 import procedure
from 顺序入口 import paths,launch,clean_env,now
from 顺序实参 import one
from 策略 import policy
import 扇区入口
TAGS=('A_L01','A_L05','A_L09','A_L13','A_L17')
def version(v):
    assert re.fullmatch('G[1-9][0-9]+',v)
def checkpilot(name,tests,delta):
    digests={k:hashlib.sha256(x.encode()).hexdigest()for k,x in delta.items()}
    covered=set();holds=set();seen=[]
    for case in tests:
        p=OUT/'短段'/name/(case+'.json');f=OUT/'短段核对'/name/p.name
        a=read(p);b=read(f)
        assert b['source']==sha(p)and b['motion_digest']==a['stamp']['proposal']==digests
        assert not b['score']and not a['stamp']['from_tray']
        assert all(r['first']>=0 for r in a['motion'])and not a['wire_bytes']and not a['fixed_steps']
        if b['terminal_observed']:holds.add(b['tag'])
        covered.add(b['tag'])
        seen.append(dict(id=case,tag=b['tag'],signed=sha(p),test=sha(f),hold=b['terminal_observed'],peak=b['max_N']))
    assert covered==set(TAGS)and holds==covered,('selected checks lack coverage',covered,holds)
    return seen
def identity(z,v):
    version(v);u,g,e,o=paths(z,v);m=e/'A/模型';p=u/'V10/新策略/联试整程/A/模型'
    s=read(o/'统一登记.json');prior=read(BASE/'统一登记.json')
    assert s['version']==v and s['parent']==sha(BASE/'统一登记.json')and s['candidate']==hashes(m)
    assert s['expanded']==prior['expanded'] and s['parameters']==prior['parameters']and s['actions']==prior['actions']
    assert s['common_toml']==sha(g/'输入/控制.toml')==prior['common_toml']
    assert s['bench_reference']==sha(OUT/'标尺.json')
    assert [a['tag']for a in s['cases']]==list(TAGS)
    for x,y in zip(s['cases'],prior['cases'],strict=True):
        assert x==dict(y,extra=False)and sha(g/'输入'/(x['cell_key']+'.toml'))==y['toml']
    for f in [m,p]:
        assert all(sha(f/k)==h for k,h in read(f.parent/'build.json')['source'].items())
    base=read(p.parent/'build.json')['source'];h=read(m.parent/'build.json')['source']
    assert set(base)==set(h)
    changes={k:d for k,d in h.items()if base[k]!=d}
    assert changes==s['controller_delta']
    assert set(changes)<={'finish/continuous.cpp','finish/光学接口.py','control/load_guard.hpp'}
    assert all('J35_SLICE'not in (m/k).read_text() for k in changes)
    cpp=(m/'finish/continuous.cpp').read_text()
    assert not any(t in cpp for t in [*TAGS,'trial.id','trial.scene','trial.supply'])
    assert [k.strip()for k in cpp.splitlines()if 'trial.seed'in k]==['transducer::RootBridge daq(p.m,trial.seed);']
    assert 'J35_LAST_SLICE'not in (m/'finish/continuous.cpp').read_text()
    assert all((m/k).read_bytes()==(p/k).read_bytes() for k in ['inspection.py','main.py','finish/evaluate.py','finish/schedule.py','finish/plant.hpp','finish/drive.py','physics/rod.hpp','physics/coupling.hpp','twin/sensor.py','finish/视觉止口.py','finish/双侧余隙.py','control/wrench.hpp'])
    assert sha(o/'运行差异.patch')==s['source_patch']
    return s
def register(z,v,name,tests):
    version(v);u,g,e,o=paths(z,v);m=e/'A/模型';prior=u/'V10/新策略/联试整程/A/模型'
    prev=扇区入口.identity(z,'V10');delta=policy(u,name)
    summary=OUT/'短段预选'/(name+'_复核.json')
    selected=read(summary)
    assert selected['all_terminal'] and not selected['full_trial']
    assert selected['source']==sha(OUT/'短段预选'/(name+'.json'))
    assert tests==[row['episode']for row in selected['trials']]
    gate=checkpilot(name,tests,delta)
    # Challenge warm observations where the old test can be confounded by
    # almost stationary sleeve motion. Do not accept unresolved evidence.
    counter=[]
    for path in sorted((OUT/'短段核对'/name).glob('A_L??_*.json')):
        record=read(path)
        if path.stem in tests:continue
        assert record['motion_digest']==selected['controller']
        assert record['source']==sha(OUT/'短段'/name/path.name)
        if record['last_depth']<15.0114 and record['final_stop_N']==0.:
            assert not record['sole_permit'] and not record['terminal_observed']
        if record['probes']['data'] and record['final_stop_N']==0.:
            assert not any(i['actual_permit']for i in record['probes']['data'])
        counter.append(dict(key=path.stem,sha=sha(path),terminal=record['terminal_observed'],permitted=record['sole_permit']))
    assert not (o/'统一登记.json').exists() and not (e/'整程').exists() and logbelow(u)>9
    card=read(prior.parent/'build.json')
    assert set(delta)<=set(card['source'])
    o.mkdir(exist_ok=True,parents=True);(e/'整程').mkdir(parents=True)
    shutil.copytree(u/'V10/输入',g/'输入');shutil.copytree(BASE/'动作参数',o/'动作参数')
    shutil.copytree(prior,m,ignore=shutil.ignore_patterns('bin','__pycache__','*.log','*.pyc'))
    (m/'bin').mkdir()
    for pat in ('*.bvh','prefix-*.so','entry-*.so','replay-*'):
        for ff in (prior/'bin').glob(pat):shutil.copy2(ff,m/'bin'/ff.name)
    patch=[];changes={}
    for key,txt in sorted(delta.items()):
        original=(prior/key).read_text();assert txt!=original
        patch+=difflib.unified_diff(original.splitlines(keepends=True),txt.splitlines(keepends=True),fromfile='a/'+key,tofile='b/'+key,n=3)
        (m/key).write_text(txt)
        changes[key]=card['changes'][key]=card['source'][key]=sha(m/key)
    (o/'运行差异.patch').write_text(''.join(patch))
    card['predecessor']=prev['candidate']['build']
    write(m.parent/'build.json',card)
    sp.run([sys.executable,'-Bu','-c',"""import sys
sys.path.insert(0,'finish')
from native import build
for name in ('continuous','early','spans'):print(build(name).name,flush=True)"""],cwd=m,env=clean_env(),check=True)
    build=hashes(m);assert len(build['native'])==6
    assert all(sha(m/k)==value for k,value in changes.items())
    names=['整程入口.py','策略.py','驱动.py','单握.py','支点.py','视野.py','执行约束.py','台架参考.py','短段.py','短段核对.py','同批检查.py']
    spec=dict(version=v,parent=sha(BASE/'统一登记.json'),order=sha(BASE.parent/'追加顺序.json'),
        cases=[dict(x,extra=False) for x in prev['cases']],candidate=build,registered=now(),name=name,
        launcher=sha(Q/'顺序入口.py'),generator={ff:sha(HERE/ff)for ff in names},controller_delta=changes,source_patch=sha(o/'运行差异.patch'),
        changes=sorted(changes),bench_reference=sha(OUT/'标尺.json'),short_gate=gate,pilot_summary=sha(summary),other_slices=counter,
        **{k:prev[k]for k in ('expanded','common_toml','parameters','actions','external_fields')},
        requirement='Same five known ground tasks, identical motion law and plan. Independent fresh starts, same contact model, hardware guard, camera veto and original evaluator. No new test-set generalisation estimate.')
    write(o/'统一登记.json',spec);identity(z,v)
    print('frozen',v,sha(o/'统一登记.json'),build['source'])
def start(L,z,v,tag):
    version(v);assert tag in TAGS
    spec=identity(z,v)
    assert all(sha(HERE/k)==h for k,h in spec['generator'].items())
    assert spec['launcher']==sha(Q/'顺序入口.py')
    u,g,e,o=paths(z,v)
    assert logbelow(u)>8.0
    procedure(launch,identity=identity)(L,z,v,tag)
    config=read(e/'A/build.json')['source']
    actual=one(g,spec,config,next(b for b in spec['cases'] if b['tag']==tag))
    write(o/'装载实测'/(tag+'.json'),actual)
    assert actual['fresh']and actual['controller']==spec['expanded']
if __name__=='__main__':
    assert __debug__
    z=Path(sys.argv[1]).resolve();v=sys.argv[2]
    if sys.argv[3]=='prepare':register(z,v,sys.argv[4],sys.argv[5:])
    elif sys.argv[3]=='check':print(identity(z,v)['candidate']['source'])
    else:start(Path(sys.argv[3]).resolve(),z,v,sys.argv[4])
