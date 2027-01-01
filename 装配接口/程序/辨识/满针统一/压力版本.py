"""A separately identified numerical revision. A source change is never
accepted as a byte-identical reference. Verify both hashes and the exact
edit. No alternative surface, coefficient, force cutoff or score allowed.
"""
import hashlib
base='394d5b6952fc1c4185209cc20d4463c907313fd67a6a091b2cfbcd11b9d80699'
revised='2edc750ccdc5a98c8a705821c8c0ca441a069d16a02f34e43e170cfdc57ffbdf'
key='physics/coupling.hpp'
def digest(s):return hashlib.sha256(s.encode()).hexdigest()
def verified_text(source):
    assert digest(source)==base
    old='''            mj_fwdConstraint(m,d);
            mj_mulJacVec(m,d,jac_acc.data(),d->qacc);'''
    block='''            mj_fwdConstraint(m,d);
            if(iter>=640){
                // Keep the same constraints, material history and step.
                // Refine the velocity solve before updating pressure.
                static thread_local FreeBearingBalance refine;
                refine.m=m;refine.d=d;refine.first=thrust;
                refine.elastic_start=elastic_start;refine.balance();
            }
            mj_mulJacVec(m,d,jac_acc.data(),d->qacc);'''
    count='constexpr int max_iter=640;'
    assert source.count(old)==source.count(count)==1
    out=source.replace(count,'constexpr int max_iter=4096;').replace(old,block)
    assert digest(out)==revised and 'if(sum<1.e-5)return;' in out
    return out
def check(profile):
    a=profile['original'][key];b=profile['assembly'][key]
    note=profile.get('pressure_solver')
    if not note:
        assert a==b and profile.get('unmodified_physics') is True
        return 'published'
    assert profile['model']=='S5-C' and profile['unmodified_physics'] is False
    assert note['mode']=='balance_after_limit'
    assert note['base']==a==base and note['assembled']==b==revised
    assert note['initial_steps']==640 and note['maximum']==4096 and note['residual_N']==1.e-5
    assert note['score_unchanged'] and note['material_unchanged']
    assert all(profile['assembly'][k]==profile['original'][k]for k in (
        'main.py','physics/mate_tables.hpp','physics/contact.hpp','physics/root_bridge.hpp',
        'physics/orbit.hpp','physics/rod.hpp','finish/plant.hpp','finish/station.hpp','finish/insert_load.hpp',
        'finish/socket.bin','finish/evaluate.py','inspection.py','twin/sensor.py','data/grasp.xml','data/surfaces.npz'))
    return note['mode']
def register(source,folder,experiment):
    import json,difflib
    evidence=json.loads(experiment.read_text())
    assert evidence['diagnostic_only']and evidence['N']==214100
    active=evidence['runs']
    assert all(active[k]['early_same'] for k in ('stock','long','polish','tight_tail'))
    assert active['stock']['outer_iter']==640 and active['long']['outer_iter']==4096
    assert active['stock']['unsuccessful'] and active['long']['unsuccessful']
    assert active['polish']['residual_last_N']<1.e-5 and active['tight_tail']['residual_last_N']<1.e-7
    assert evidence['tolerance_sensitivity']['maximum_difference_N']<1.e-7
    result=verified_text(source)
    delta=''.join(difflib.unified_diff(source.splitlines(True),result.splitlines(True),fromfile='published/'+key,tofile='research/'+key))
    (folder/'数值求解差异.patch').write_text(delta)
    sub={k:active[k] for k in ('stock','long','polish','tight_tail')}
    return result,dict(mode='balance_after_limit',base=base,assembled=revised,initial_steps=640,maximum=4096,
        residual_N=1.e-5,score_unchanged=True,material_unchanged=True,patch=digest(delta),
        compared=digest(json.dumps(sub,sort_keys=True,separators=(',',':'))),verification='P66/记录/C_L19/试插求解对照.json')
