"""Use the same controller, build and launch gate for the new torque
measurement. Register the added sources and the explicitly shared motion
rule. The actual start and binary identity checks are inherited verbatim."""
from 支点 import *
from 同握估计 import policy
from 同参核查 import procedure
import 整程入口,inspect

def register(z,v,name,tests):
    assert name in ('transit','coherent')and v not in ('V10','G11')
    diff=policy(z/'新策略/同版地面',name)
    h=[x for x in diff if x=='control/load_guard.hpp']
    assert bool(h)==(name=='coherent')
    if h:
        x=h[0]
        from 同握估计 import correction
        g=z/'新策略/同版地面/G11/新策略/联试整程/A/模型'
        assert correction((g/x).read_text())==diff[x]
    ep=整程入口.register
    text=inspect.getsource(ep)
    token="    spec=dict(version=v,parent=sha(BASE/'统一登记.json'),"
    assert text.count(token)==1
    text=text.replace(token,"""    names+=['运动测矩.py','正转短段.py','动窗登记.py','同握估计.py']
    spec=dict(version=v,parent=sha(BASE/'统一登记.json'),
        precursor=sha(BASE.parent/'G11/统一登记.json'),observer='motion_conditioned_24_12',
        history_correction='settled_to_loaded_probe'if name=='coherent'else'unchanged',
        measurement_check=sha(HERE/'正转短段.py'),""")
    ns=dict(ep.__globals__,policy=policy)
    exec(compile(text,'<motion-registration>','exec'),ns)
    ns[ep.__name__](z,v,name,tests)
if __name__=='__main__':
    assert __debug__;register(Path(sys.argv[1]).resolve(),sys.argv[2],sys.argv[3],sys.argv[4:])
