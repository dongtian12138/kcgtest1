"""Freeze one controller after the shared terminal and disproof runs.
No profile, previous motion or simulator state is used to start a full run."""
from 支点 import *
import inspect,整程入口
from 名义可用传矩 import policy
from 同握估计 import correction
def register(z,v,name,tests):
    assert name in ('proportional','poolrate','scaled','shared_rate','pooled','stroke')
    assert v not in ('G11','G12')
    u=z/'新策略/同版地面'
    motion=policy(u,name)
    prior=read(BASE.parent/'G12/统一登记.json')
    for key in ['control/load_guard.hpp','finish/光学接口.py']:
        assert hashlib.sha256(motion[key].encode()).hexdigest()==prior['controller_delta'][key]
    # Validate the only changed source relative to the pre-test reference.
    assert hashlib.sha256(motion['finish/continuous.cpp'].encode()).hexdigest()!=prior['controller_delta']['finish/continuous.cpp']
    body=inspect.getsource(整程入口.register)
    mark="    spec=dict(version=v,parent=sha(BASE/'统一登记.json'),"
    assert body.count(mark)==1
    body=body.replace(mark,"""    names+=['运动测矩.py','正转短段.py','同握估计.py','协同限速.py','名义可用传矩.py','联动短测.py','联动登记.py']
    if name=='stroke':names.append('单次做功.py')
    spec=dict(version=v,parent=sha(BASE/'统一登记.json'),
        proof_measure='stroke_work'if name=='stroke'else'dual_time_and_work',
        precursor=sha(BASE.parent/'G11/统一登记.json'),observer='motion_conditioned_24_12',
        prior_pilot=sha(BASE.parent/'G12/统一登记.json'),
        history_correction='settled_to_loaded_probe',
        allocation='limited_share'if name in ('pooled','poolrate','proportional','stroke')else'equal',
        charge='increment'if name in ('scaled','proportional','stroke')else'cap'if name in ('poolrate','shared_rate')else'unchanged',
        measurement_check=sha(HERE/'正转短段.py'),""")
    space=dict(整程入口.register.__globals__,policy=policy)
    exec(compile(body,'<actuator-registration>','exec'),space)
    space['register'](z,v,name,tests)
if __name__=='__main__':
    assert __debug__;register(Path(sys.argv[1]).resolve(),*sys.argv[2:4],sys.argv[4:])
