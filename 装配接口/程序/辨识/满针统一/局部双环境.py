"""Repeat the physical field and harness checks on a completed local
rollout. A local branch has its own identity and does not earn a grade.
No inferred prehistory. Use the true simulated input and the branch ledger.
"""
import inspect
import 双环境回读 as full
from 进度 import *
from 指令 import once
from 接触扇区 import get
def audit(v,t,key):
    p,g,o=paths(v,t)
    choice=D/v/key;reference=O/v/(key+'.json')
    branch=choice/'记录'
    assert reference.is_file() and not read(branch/'run.json')['warnings']
    q=read(reference);stamp=read(choice/'登记.json')
    assert not stamp['scored']and not q.get('score',q.get('scored',True))
    assert read(branch/'receipt.json')['registration']==sha(choice/'登记.json')
    obs=read(o/'登记.json')
    source=inspect.getsource(full.inspect)
    source=once(source," and (p/'orbit.f64').exists()==orb"," and local_orbit==orb")
    source=once(source,"    y=raw(p/'harness.f64',240)","    y=fetch('loom.f64',240)")
    source=once(source,"        x=raw(p/'orbit.f64',42)","        x=fetch('orbit.f64',42)\n        assert len(x)==len(y)and np.max(abs(x[:,0]-y[:,0]))<3.e-7")
    log=branch/'orbit.f64';arch=D/v/'试段存储/清单.json'
    real=log.exists()or(arch.is_file()and log.relative_to(D/v).as_posix()in read(arch))
    values={}
    def fetch(k,w):
        x=get(v,branch/k,w);values[k]=hashlib.sha256(memoryview(x)).hexdigest()
        return x
    scope=dict(vars(full),fetch=fetch,local_orbit=real)
    exec(compile(source,'<local physical check>','exec'),scope)
    ans=scope['inspect'](v,t,False)
    # The physical registration belongs to the source. The pilot has
    # its own compiled action program and, potentially, paired camera.
    ans['parent_program']=ans.pop('program')
    ans['parent_actuator']=ans.pop('actuator')
    ans.update(pilot=stamp['program'],scored=False,trial_steps=read(reference).get('steps',q.get('count')),
      original=sha(choice/'登记.json'),audit_used_for_control=False,report=sha(reference),sampling=values,reader=sha(Path(__file__)))
    assert abs(ans['trial_steps']/32-ans['recorded_harness_samples'])<1.
    assert ans['scene']==obs['scene']
    write(O/v/'段内环境'/('-'.join(Path(key).parts)+'.json'),ans)
if __name__=='__main__':assert __debug__;audit(*sys.argv[1:])
