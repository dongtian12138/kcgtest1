"""Reconcile physical, native and independent observations without
relaxing the original activation, holding, or withdrawal requirements."""
import hashlib,json,sys
from pathlib import Path
O=Path(__file__).resolve().parents[3]/'验证/满针统一'
def read(f):return json.loads(f.read_text())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def check(v,t):
    directory=O/v;case=directory/'记录'/t
    conf=read(directory/'定版.json');cfg=read(case/'实际装载.json');original=read(case/'登记.json')
    assert original['lock']==sha(directory/'定版.json')and cfg['run']==sha(case/'登记.json')
    assert cfg['program']==conf['root']==original['program']
    assert cfg['compiled']==conf['compiled']and cfg['model']==conf['baseline']
    assert cfg['fresh'] and original['from_tray'] and cfg['cell']==original['task']
    assert original['scene']==cfg['conditions']
    if cfg['observed_schedule']:assert cfg['count']>0
    meta=read(case/'原生复核.json');assert meta['manifest']==cfg['manifest'] and meta['outcome']==cfg['grade']
    assert meta['original_result']==cfg['result']and meta['scoring']==conf['original']['finish/evaluate.py']
    assert meta['native_rc']==0 and len(meta['surface']['matched_arrays'])>=42
    rec=read(case/'整程.json')
    assert rec['record']==cfg['result'] and rec['original']==cfg['grade']and rec['environment']==cfg['lab']
    assert rec['outcome']==(cfg['grade']=='SEATED_AND_LOADED')
    if conf.get('pressure_solver'):
        from 压力版本 import check as check_numeric
        assert check_numeric(conf)=='balance_after_limit'
        assert sha(directory/'数值求解差异.patch')==conf['pressure_solver']['patch']
    else:assert conf['assembly']['physics/coupling.hpp']==conf['original']['physics/coupling.hpp']
    for k in ['main.py','data/grasp.xml','data/surfaces.npz','physics/rod.hpp','physics/contact.hpp',
              'physics/orbit.hpp','physics/mate_tables.hpp','physics/root_bridge.hpp',
              'finish/plant.hpp','finish/insert_load.hpp','finish/evaluate.py','inspection.py','twin/sensor.py']:
        assert conf['assembly'][k]==conf['original'][k]
    assert rec['input']==sha(case/'实际装载.json') and rec['proof']==sha(case/'控制标尺.json')
    assert rec['force_record']==sha(case/'指力.json')and rec['registered']==cfg['run']
    peak=read(case/'指力.json');assert peak['manifest']==cfg['manifest']
    assert [p['windows']['0']['N'] for p in peak['all']]==rec['peak']
    assert [p['windows']['100']['N'] for p in peak['all']]==rec['peak100']
    assert peak['actual_steps']==rec['steps']==peak['early_steps']+peak['late_steps']
    assert peak['late_steps']==rec['steps_7680']
    probe=read(case/'控制标尺.json')
    assert probe['encoder_packets']==peak['late_steps']//32
    assert probe['calibration']['reference_Nm']==conf['reference']and probe['calibration']['bench']==conf['bench']
    good=[p for p in rec['openings']if p['permit']]
    votes=[p for p in probe['check']if p['raw_approval']]
    assert len(votes)==len(good)<=1
    if good:
        a=good[0];q=votes[0]
        assert a['turn']==q['turn']and q['opening']==a['open']==a['turn']+5
        assert probe['release']==dict(turn=a['turn'],open=a['open'])
        assert q['check_passed'] and q['visual']==1 and q['observed']>q['threshold']
        assert q['work']>q['required']and q['available']>=.55
    passed=rec['short_verified']
    continuation=None
    if passed:
        assert rec['outcome']and all(rec['checks'].values())and rec['retained3']==23040 and rec['hold_hand_free']
        assert len(good)==1 and good[0]['verified'] and good[0]['retained']==good[0]['total']
        assert good[0]['active_min']==128 and min(good[0]['shoulder_min_N'],good[0]['thread_min_N'])>0
        assert not rec['fixture_count'] and rec['geometry']['min_gap_mm']>0 and rec['geometry']['cable_reserve_mm']>0
        if (case/'保持60秒.json').exists():
            arc=read(case/'保持60秒.json');assert arc['origin']==sha(case/'整程.json')
            file=directory/'延长'/(t+'.json')
            assert arc['result']==sha(file)
            e=read(file);a=e['windows'][-1]
            assert e['evidence']==rec['record']and e['score_unchanged']==rec['original']
            assert e['samples']==sha(file.with_suffix('.csv'))and e['rows']==a['total']==460800
            assert len(e['streams'])==8 and all(z['matched']and z['sha']==z['source']for z in e['streams'].values())
            if cfg['lab']=='轨道':assert arc['orbit']['matched']>=720
            assert a==arc['summary']
            continuation=arc['observed']
            if continuation:
                assert a['pair_min']==128 and min(a['low_stop_N'],a['low_thread_N'],a['seal_low_N'])>0
                assert a['bad_steps']==a['touching_steps']==e['fixture_steps']==e['hand_steps']==e['wire_touches']==0
    stats=read(case/'回放提取.json')['receipt']if(case/'回放提取.json').is_file()else None
    if stats:
        assert stats['trial_manifest']==cfg['manifest']and stats['active_pairs']==128
        assert stats['raw_steps']==peak['actual_steps']and stats['lab']==cfg['lab']
        assert all(abs(b-d)<1.e-4 for b,d in zip(stats['kit_peaks_N'],peak['peak_N'],strict=True))
    print(v,t,cfg['lab'],cfg['grade'],'3s',passed,'60s',continuation,'peak',round(max(rec['peak']),3))
    return dict(tag=t,variant=v,approved=bool(continuation and passed),short=passed,execution=cfg['program'],receipt=cfg['manifest'],
          controller=rec['controller'],opening=good,check=rec['checks'],arm=cfg['actuator'],sensor=cfg['config'],condition=cfg['conditions'],table=cfg['table'])
if __name__=='__main__':assert __debug__;check(*sys.argv[1:3])
