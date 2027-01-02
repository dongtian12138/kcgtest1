"""Promote one bounded program to a fresh ground candidate. No solver
state, action sequence, camera frame or controller history is reused.
Reconstruct the complete S5 adapter before applying the pilot change."""
from 公用 import *
def resolve(parent,mode):
    from 五版 import generate
    from 试段 import control
    from 持握 import change_pinch
    assert fifth(parent)and mode.isidentifier()
    old=spec(parent)
    if mode=='axis_transport':
        # Only the conversion of the delivered wrist orientation changes.
        # Recreate both C++ sources and all other inherited files first.
        from 轴系短段 import revised
        data,origin=resolve(parent,'exact')
        key='finish/cable_view.py'
        assert sha(cmodel(parent)/key)==old['assembly'][key]
        candidate=revised(data[key])
        test=read(O/parent/'轴系自检.json')
        digest=hashlib.sha256(candidate.encode()).hexdigest()
        assert digest==test['firmware_proposed'] and test['firmware_before']==old['assembly'][key]
        assert test['algebra_only'] and test['direct_error_max']<4e-15
        evidence={}
        for branch in sorted((O/parent/'轴系短段/axes').glob('C_???_0_[0-9]*.json')):
            if '-'in branch.stem:continue
            q=read(branch)
            assert not q['scored'] and not q['from_tray'] and q['program']==old['root']
            assert q['policy']['control']==digest and q['policy']['original_control']==old['assembly'][key]
            assert q['launch']==sha(D/branch.relative_to(O).with_suffix('')/'登记.json')
            evidence[branch.name]=dict(sha=sha(branch),status=q['reason'],steps=q['samples'])
        assert evidence
        data[key]=candidate
        origin['assembly'][key]=digest
        origin['frame']=dict(source=key,original=old['assembly'][key],applied=digest,
            controller_only=True,header=sha(O/parent/'轴系自检.json'),trials=evidence)
        return data,origin
    pilot=D/parent/'短测库'/mode
    trial=read(pilot/'build.json')
    # The ordinary recipe is for controller-only changes. A diagnostic
    # local header must never disappear from a promoted program's identity.
    assert 'isolated_contact' not in trial and not (pilot/'plant.hpp').exists()

    assert trial['mode']==mode and trial['base']==sha(O/parent/'定版.json')
    assert trial['binary']==sha(pilot/'slice.so')and trial['bounded']==sha(pilot/'slice.cpp')
    data=generate('efficiency')
    base=cmodel(parent)
    key='finish/continuous.cpp';sup='control/load_guard.hpp'
    # An already registered optical pair is read by the bounded pilot
    # from this exact model. Preserve both files without applying the
    # observer transform for the second time.
    obs=('finish/光学接口.py','finish/外环角观测.py')
    inherited=obs[1]in old['assembly']
    if inherited:
        assert 'optics'not in trial and 'install_band('in (base/key).read_text()
        for k in obs:
            assert sha(base/k)==old['assembly'][k]
            data[k]=(base/k).read_text()
            assert hashlib.sha256(data[k].encode()).hexdigest()==old['assembly'][k]
    # A subsequent change to grip control inherits the already corrected
    # camera handoff as well. Require the registration that introduced it.
    inherited_frame=(old.get('promoted') or {}).get('frame')
    if inherited_frame:
        name=inherited_frame['source']
        assert name=='finish/cable_view.py'and inherited_frame['applied']==old['assembly'][name]==sha(base/name)
        data[name]=(base/name).read_text()
    for k,x in data.items():
        if k not in {key,sup}:
            assert (base/k).read_text()==x,k
    current=(base/sup).read_text()
    data[key]=control(parent,mode)
    data[sup]=change_pinch(mode,current)
    h={k:hashlib.sha256(data[k].encode()).hexdigest()for k in [key,sup]}
    assert h[key]==trial['program']and h[sup]==trial.get('regulator',sha(base/sup))
    assert key in old['assembly']and sup in old['assembly']
    if inherited:assert 'install_band('in data[key]
    elif 'install_band('in data[key]:
        from 视觉落指 import ids,files
        assert ids(base,mode)==trial['optics']
        data.update(files(base,mode))
    assert not any(token in data[key]+data[sup]for token in [
        'J35_SLICE','J35_LAST_SLICE','J35_BOUNDARY_IO','trial.id','C_L','J35_INLET_TRACE','J599_INLET_TRACE','F_ORBIT_LEDGER'])
    origin=dict(parent=parent,trial=trial,assembly=h,base=old['root'],check=sha(Path(__file__)))
    if inherited_frame:
        origin['frame']=inherited_frame
        origin['assembly'][inherited_frame['source']]=inherited_frame['applied']
    return data,origin
if __name__=='__main__':
    assert __debug__
    print(resolve(*sys.argv[1:3])[1]['assembly'])
