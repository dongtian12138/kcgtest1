"""Refresh the derivative library cache before registration, never after.
Same controller, same sensors, same plant, no alias exceptions. Compare
all six built byte sequences with the preflight and exercise normal imports."""
from 支点 import *
import 联动登记,整程入口,inspect,subprocess as sp
def replace_once(s,k,v):
    assert s.count(k)==1,k
    return s.replace(k,v)
def recompile(source):
    source=replace_once(source,"('*.bvh','prefix-*.so','entry-*.so','replay-*')","('*.bvh','replay-*')")
    source=replace_once(source,'from native import build','''from native import build
from twin.build import compile_unit
for module in ('prefix','entry'):print(compile_unit(module).name,flush=True)''')
    source=replace_once(source,"names+=['运动测矩.py'","names+=['冷编译登记.py','运动测矩.py'")
    return source
def register(z,v,name,tests):
    src=inspect.getsource(联动登记.register)
    src=replace_once(src,"    exec(compile(body,","    body=recompile(body)\n    exec(compile(body,")
    scope=dict(vars(联动登记),recompile=recompile)
    exec(compile(src,'<pre-register-all-units>','exec'),scope)
    scope['register'](z,v,name,tests)
    coldcheck(z,v)
def coldcheck(z,v):
    u,g,e,out=整程入口.paths(z,v)
    older=BASE.parent/'G13/统一登记.json';original=read(older)
    m=e/'A/模型';s=整程入口.identity(z,v)
    prev=u/'G13/新策略/联试整程/A/模型';prior=original['candidate']
    inventory=整程入口.hashes(prev)
    assert all(inventory[k]==val for k,val in prior.items()if k!='native')
    assert all(inventory['native'][k]==h for k,h in prior['native'].items())
    added={k:h for k,h in inventory['native'].items()if k not in prior['native']}
    assert sorted(k.split('-')[0]for k in added)==['entry','prefix']
    for k,h in added.items():
        old,=[f for f,c in prior['native'].items()if c==h and f.split('-')[0]==k.split('-')[0]]
        assert (prev/'bin'/old).read_bytes()==(prev/'bin'/k).read_bytes()
    for k in ('common_toml','parameters','actions','expanded','cases','controller_delta','source_patch','short_gate','observer','charge','allocation','proof_measure'):
        assert s[k]==original[k],k
    assert all(s['candidate'][k]==prior[k]for k in prior if k!='native')
    current=s['candidate']['native']
    assert len(current)==6 and set(current.values())==set(prior['native'].values())
    for k,h in current.items():
        assert inventory['native'][k]==h
        assert (m/'bin'/k).read_bytes()==(prev/'bin'/k).read_bytes()
    # Exercise exactly the normal imports and builder paths in a new process.
    sp.run([sys.executable,'-Bu','-c',"""import sys
sys.path.insert(0,'finish')
from native import build
from twin.build import compile_unit
from physics.build_surface import prepare
from pathlib import Path
for name in ('entry','prefix'):print(compile_unit(name).name,flush=True)
for name in ('continuous','early','spans'):print(build(name).name,flush=True)
print(prepare(Path.cwd()).name,flush=True)
"""],cwd=m,env=整程入口.clean_env(),check=True)
    assert 整程入口.identity(z,v)==s
    partial=prev.parents[1]/'整程/A_L01'
    assert not (partial/'result.json').exists()
    doc=dict(preflight=sha(older),prior_unscored_input=sha(partial/'input.json'),
        prior_unscored_status='interrupted after keying during transfer due to duplicate cache file names, before first driven turn',
        score_included=False,initial=prior['native'],unregistered_duplicates=added,actual=current,
        verified_bytes=True,controller=prior['source'],registration=sha(out/'统一登记.json'),
        normal_rebuild_no_new_files=True,code=sha(Path(__file__)))
    write(out/'冷编译比对.json',doc)
    print('identical content for all six native products, exact file set on second build')
if __name__=='__main__':
    assert __debug__
    root=Path(sys.argv[1]).resolve();v=sys.argv[2]
    if sys.argv[3]=='check':coldcheck(root,v)
    else:register(root,v,sys.argv[3],sys.argv[4:])
