"""Preserve unsuccessful trials including rejection by the old verifier.
This records a provenance diagnosis. A negative record never earns a pass.
"""
from pathlib import Path
import sys,csv
from 比对实参 import report,sha,read,write
def rejected(a):
    assert not a['native_ok']and a['native_rc']!=0
    assert a['grade']==a['receipt']['score']=='STOP_UNRESOLVED'
    assert not any(a.get(k)for k in ['hold','force_check','passed','checks','actual_retreat_mm','mechanical_observation','departure'])
    assert a['witness_epochs']['permitted'] is None
    assert not any(int(row['release'])for row in a['regrasp'])
    assert any(int(row['accepted'])for row in a['preload'][:-1])
    assert a['preload'][-1]['accepted']=='0' or a['regrasp'][-1]['work']=='0' or a['regrasp'][-1]['views']!='1'
    # Both flags below refer to the last attempted pair only. A first vote
    # in the prior grip is why the one-grip inspection fails on this case.
    assert a['regrasp'][-2]['original']=='1' and a['regrasp'][-2]['release']=='0'
    assert int(a['regrasp'][-1]['turn'])==int(a['regrasp'][-2]['turn'])+15
    assert a['regrasp'][-1]['repeat']=='1'
    assert a['gap'][-1]['permit']=='0'
def observe(U,v,tag):
    t=U/v/'新策略/联试整程/整程'/tag;mt=t.with_name(tag+'-meter')
    folder=report/v/'地面';root=folder/'整程'/(tag+'.json');a=read(root)
    if a['native_ok']:return
    rejected(a)
    r=a['receipt'];c=read(mt/'checked.json');fail=mt/'independent.log'
    assert c['native_rc']==a['native_rc'] and c['metrics_rc']==0
    assert sha(fail)==c['external_verification']
    assert 'ValueError: 开指证据不足的中止记录不符' in fail.read_text()
    assert c['original_result']==r['trial_result']==sha(t/'result.json')
    assert c['manifest']==r['trial_manifest']==sha(t/'manifest.json')
    h=read(t/'manifest.json')
    for k,digest in h.items():
        p=t/k
        assert p.resolve().is_relative_to(t.resolve()) and sha(p)==digest,k
    for k in ('regrasp','gap','preload','qualification','pair','events'):
        x='finish/trajectory.csv.'+k
        assert h[x]==a[k+'_sha']
        with (t/x).open()as f:assert a[k]==list(csv.DictReader(f))
    end=read(t/'finish/end.json')
    assert end['result']=='transfer inconclusive'and not(t/'clearance.json').exists()
    assert read(t/'result.json')['outcome']==a['grade']
    assert c['summary']==sha(mt/'summary.json')
    result=dict(version=v,case=tag,reason=a['grade'],receipt=sha(root),manifest=c['manifest'],files=len(h),result=c['original_result'],
         old_verification=c['external_verification'],native_rc=a['native_rc'],accepted=False,mechanical=False,
         code=sha(Path(__file__)),stop=end['result'],desired_by_inspector='pause at the end, no accepted individual test anywhere',
         earlier_acceptances=[int(row['index'])for row in a['preload'][:-1]if int(row['accepted'])],
         last_open=a['gap'][-1],last_pause=a['preload'][-1]['pause'],events=a['events'],retreated=False)
    write(folder/'核验拒绝'/(tag+'.json'),result)
    print(v,tag,'native rejection preserved',a['grade'],len(h),result['earlier_acceptances'],result['last_open'])
def usable_for_diagnosis(folder,a):
    if a['native_ok']:
        assert a['native_rc']==0
        return
    rejected(a)
    k=a['name']+'.json';u=read(folder/'核验拒绝'/k)
    assert u['native_rc']==a['native_rc']and u['reason']==a['grade']
    assert u['receipt']==sha(folder/'整程'/k)and not (u['accepted']or u['mechanical']or u['retreated'])
    assert u['result']==a['receipt']['trial_result']and u['manifest']==a['receipt']['trial_manifest']
    assert u['code']==sha(Path(__file__))and u['files']>0
if __name__=='__main__':assert __debug__;observe(Path(sys.argv[1]),*sys.argv[2:])
