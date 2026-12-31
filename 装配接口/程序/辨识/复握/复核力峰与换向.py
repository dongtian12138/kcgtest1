"""Read-only checks for the public time-step and reversal records."""
from pathlib import Path
import json,csv,math,hashlib
here=Path(__file__).resolve().parent;v=here.parents[2]/'验证/换抓'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def read(f):return json.loads(f.read_text())
def check(folder):
    for observation in sorted((folder/'整程').glob('*.json')):
        base=read(observation);name=observation.stem
        f=folder/'瞬时失载'/observation.name
        if not f.exists():continue
        doc=read(f);assert doc['trajectory']==base['receipt']['trial_manifest']
        assert doc['source']==sha(here/'失载对照.py')
        assert doc['positive_ring_0_to_3']==[sum(i['with_0_to_3_fingers'][a]for i in base['ring_ledger']if i['kind']==6)for a in range(4)]
        pulses=list((folder/'瞬态').glob(name+'_*.json'))
        if not pulses:continue
        act={r['first']for r in doc['events']if r['count']==1}
        assert {read(p)['step_zero']for p in pulses if read(p)['event']=='zero'}==act
        for p in sorted(pulses):
            b=read(p)
            assert b['source']==sha(f)and b['referenced']==doc['digest']['2.f64']
            assert b['driver']in {sha(here/k)for k in ('瞬态复验.py','单抓多窗.py','承载峰窗.py','复证峰窗.py')}
            assert b['unchanged'] and b['original_rate']==7680
            assert [r['factor']for r in b['rows']]==[1,2,4,8,16,32,64]
            for r in b['rows']:
                assert r['rate']==7680*r['factor']
                assert sum(r['ring_0_to_3'])==(b['stop_step_exclusive']-b['start_step'])*r['factor']
                assert abs(r['unloaded_us']-r['ring_0_to_3'][0]*1.e6/r['rate'])<1.e-8
                for j in range(3):
                    assert r['peak_N'][j]+1.e-7>=max(r[k][j]for k in ['average_peak_1ms_N','average_peak_10ms_N'])
            if b['event']=='peak':
                # The short window and the independent monitor are binary64.
                # The primary kit vector stream is float32, with the observed
                # sensor-to-kit difference carried in the original receipt.
                assert max(b['rows'][0]['peak_N'])==max(base['receipt']['independent_N'])
                assert abs(max(b['rows'][0]['peak_N'])-max(base['simultaneous'][-1]['peak_N']))<=base['receipt']['max_replay_diff_N']
                a=folder/'分指细化'/observation.name
                if a.exists():
                    d=read(a);assert d['source']==sha(p) and d['table']==sha(a.with_suffix('.csv'))
                    assert d['program']==sha(here/'峰窗分指.py') and len(d['entries'])==21
                    for j in d['entries']:
                        r=next(t for t in b['rows']if t['factor']==j['factor'])
                        k=j['kit']-1
                        assert abs(j['peak_N']-r['peak_N'][k])<1.e-8
                        assert j['integrated_force_magnitude_Ns']<=j['force_norm_integral_Ns']+1.e-6
                        assert abs(j['normal_moment_Nm']+j['tangent_moment_Nm']-j['net_moment_Nm'])<1.e-6
                for a in (folder/'峰点旁录').glob(name+'_*.json'):
                    u=read(a);r=next(t for t in b['rows']if t['factor']==u['factor'])
                    assert u['source']==sha(p)and u['samples']==sha(a.with_suffix('.csv'))
                    assert u['compared']['2.f64']==r['sha'] and len(u['compared'])==7
                    assert u['driver']==sha(here/'触点旁录.py') and u['observer']==sha(here/'峰值旁录.hpp')
                    for h in u['peak_details']:
                        assert h['peak_N']==r['peak_N'][h['kit']-1]
                        assert h['max_normal_N']>=sum(w['normal_N']for w in h['peak'])-1.e-8
            print(name,b['stage'],b['event'],b['step_zero'],*[round(max(z['peak_N']),2)for z in [b['rows'][0],b['rows'][-1]]])
def axes():
    a=read(v/'轴向/换向分解.json');assert a['version']==sha(here/'位移拆分.py')
    assert not a['control_use']
    for x in (a['returns'],a['pulls'],*[u['segments']for u in a['arm']]):
        for r in x:assert abs(r['ring_socket_mm']-r['body_socket_mm']-r['ring_body_axial_mm'])<1.e-7
    build=read(v/'独立生成.json')
    for tab in build['applied'].values():
        for side in tab.values():
            assert side['verified_non_metadata'] and set(side['differences'])<={'finish/overlap.o'}
            x,y=side['objects']
            assert x['device']==y['device'] and x['except_file_symbol']==y['except_file_symbol']
    print('robot segments',sum(len(k['segments'])for k in a['arm']),'jig motions',len(a['returns']),'relative pulls',len(a['pulls']))
if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    axes()
    for root in (v/'地面',v/'提前验证/地面',v/'静置验证/地面',v/'投影验证/地面',v/'定心验证/地面',v/'联试验证/地面'):check(root)
