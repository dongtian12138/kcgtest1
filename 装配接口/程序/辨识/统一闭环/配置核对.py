"""Check the family of locked local runs without editing existing receipts."""
from 支点 import *
def model_rules(spec):
    active=spec.get('observer')=='motion_conditioned_24_12'
    if active:
        assert spec['precursor']==sha(BASE.parent/'G11/统一登记.json')
        assert spec['measurement_check']==sha(HERE/'正转短段.py')
        if 'prior_pilot'in spec:
            name=spec['name']
            assert spec['prior_pilot']==sha(BASE.parent/'G12/统一登记.json')
            assert name in ('pooled','poolrate','proportional','shared_rate','scaled','stroke')
            assert spec['allocation']==('limited_share'if name in ('pooled','poolrate','proportional','stroke')else'equal')
            assert spec['charge']==('increment'if name in ('scaled','proportional','stroke')else'cap'if name in ('poolrate','shared_rate')else'unchanged')
            assert spec['proof_measure']==('stroke_work'if name=='stroke'else'dual_time_and_work')
            smooth=True
        else:
            assert spec['name']in ('coherent','transit')
            smooth=spec['name']=='coherent'
        assert spec['history_correction']==('settled_to_loaded_probe'if smooth else 'unchanged')
    else:
        assert spec['version']=='G11' and spec['name']=='bounded'
        smooth=False
    changed=['finish/continuous.cpp','finish/光学接口.py']
    if smooth:changed.insert(0,'control/load_guard.hpp')
    assert spec['changes']==changed and sorted(spec['controller_delta'])==changed
    return active
