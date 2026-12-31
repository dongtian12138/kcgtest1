"""Same station plan, controller, sensors, guard, initial conditions and
score as the ordered build. Replace just the cable-camera direction fit."""
from pathlib import Path
import shutil,sys,os,subprocess as sp,hashlib
from 顺序入口 import (paths,read,write,sha,canonical,now,clean_env,metadata,launch,
                     identity as preceding,policy as ordered_policy)
from 同参核查 import procedure
from 封版 import hashes
from 统一扇区 import sector
here=Path(__file__).resolve().parent
def sources():
    return dict(metadata(),**{n:sha(here/n) for n in ('扇区入口.py','统一扇区.py','同参核查.py')})
def identity(z,v):
    assert v=='V10'
    u,g,e,o=paths(z,v);s=read(o/'统一登记.json');b=preceding(z,'V9')
    assert s['derived_from']==sha(o.parent/'V9/统一登记.json')and s['version']==v and s['generator']==sources()
    for n in ['parent','order','cases','common_toml','expanded','parameters','actions','external_fields','changes']:
        assert s[n]==b[n]
    m=e/'A/模型';old=u/'V9/新策略/联试整程/A/模型';original=u/'V8/新策略/联试整程/A/模型'
    assert s['candidate']==hashes(m)and b['candidate']==hashes(old)
    assert set(s['candidate']['native'].values())==set(b['candidate']['native'].values())
    k='finish/cable_view.py'
    assert (m/k).read_text()==sector((original/k).read_text())
    parent=read(old.parent/'build.json')['source'];current=read(m.parent/'build.json')['source']
    assert set(parent)==set(current) and [w for w,h in current.items()if parent[w]!=h]==[k]
    assert sha(g/'输入/控制.toml')==s['common_toml']
    for r in s['cases']:
        assert sha(g/'输入'/(r['cell_key']+'.toml'))==r['toml']
    return s
def lock(L,z,v):
    assert v=='V10'
    u,g,e,o=paths(z,v);reg=o/'统一登记.json'
    if reg.exists():identity(z,v);return
    b=preceding(z,'V9');k='finish/cable_view.py'
    m=e/'A/模型';old=u/'V9/新策略/联试整程/A/模型';original=u/'V8/新策略/联试整程/A/模型'
    o.mkdir(exist_ok=True,parents=True);(e/'整程').mkdir(exist_ok=True,parents=True)
    assert not list((e/'整程').iterdir())and shutil.disk_usage(u).free>306*2**30
    if not (g/'输入').exists():shutil.copytree(u/'V9/输入',g/'输入')
    if not (o/'动作参数').exists():shutil.copytree(o.parent/'V9/动作参数',o/'动作参数')
    if not m.exists():
        shutil.copytree(old,m,ignore=shutil.ignore_patterns('bin','__pycache__','*.pyc','*.log'))
        (m/'bin').mkdir()
        for pattern in ('*.bvh','prefix-*.so','entry-*.so','replay-*'):
            for f in (old/'bin').glob(pattern):shutil.copy2(f,m/'bin'/f.name)
        spec=read(old.parent/'build.json')
        (m/k).write_text(sector((original/k).read_text()))
        spec['source'][k]=spec['changes'][k]=sha(m/k)
        spec.update(candidate_parent=b['candidate']['build'],candidate_inputs=sources())
        write(m.parent/'build.json',spec)
    assert read(m.parent/'build.json')['candidate_inputs']==sources()
    sp.run([sys.executable,'-Bu','-c',"""import sys
sys.path.insert(0,'finish')
from native import build
for stage in ['continuous','early','spans']:print(build(stage).name,flush=True)"""],cwd=m,env=clean_env(),check=True)
    obj=hashes(m)
    assert len(obj['native'])==6 and set(obj['native'].values())==set(b['candidate']['native'].values())
    previews={}
    for job in b['cases']:
        if job['extra']:continue
        r=o.parent/'扇区检验'/(job['tag']+'.json');a=read(r)
        assert a['algorithm']==sha(here/'统一扇区.py') and a['proposal']==sha(m/k)
        assert a['tested']==9 and all(p['method']=='visible_sector' for p in a['results'])
        previews[job['tag']]=sha(r)
    doc=dict(b,version=v,registered=now(),derived_from=sha(o.parent/'V9/统一登记.json'),
             generator=sources(),candidate=obj,change_from_previous=[k],earlier_optical_check=previews,
             interpretation='Same controller and actuation for every task. One minimax sector fit on visible cable data. A cropped patch can still use the original boot fallback. Each trial starts from tray.')
    write(reg,doc);identity(z,v)
    print('registered',sha(reg),obj['source'],doc['expanded'])
if __name__=='__main__':
    assert __debug__
    L,z=map(lambda x:Path(x).resolve(),sys.argv[1:3]);v,cmd=sys.argv[3:5]
    if cmd=='lock':lock(L,z,v)
    else:procedure(launch,identity=identity)(L,z,v,cmd)
