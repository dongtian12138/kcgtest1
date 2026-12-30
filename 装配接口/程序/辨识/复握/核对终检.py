"""Verify the public episode summaries without access to licensed equipment."""
from pathlib import Path
import hashlib,json,math,csv
here=Path(__file__).resolve().parent;root=here.parents[2]/'验证/换抓'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def check(p):
    r=read(p);t=r['terminal'];tag=r['case']
    assert r['scored']==r['fresh_start']==r['registration']['scored']==False
    assert all(sha(here/k)==v for k,v in r['software'].items())
    ref=root/'同起点/参照'/(tag+'.json');assert sha(ref)==r['same_reference']
    c=read(ref);assert r['registration']['station']==c['at'] and len(r['common'])==7
    if r['variant']!='brake':
        assert r['common_high_rate']==c['steps'] and r['original'][0]==c['expected']
        for k,v in r['common'].items():
            assert v['hash']==c['streams'][k]['hash'] and v['shared']==c['streams'][k]['rows']
    for v,x in zip(r['regrasp'],r['original'],strict=True):
        assert v['turn']==x['turn'] and v['original']==x['current']
        if v['release']=='1':assert all(v[k]=='1'for k in ['repeat','valid','balanced','work','views'])and v['ambiguous']=='0'
    assert all(v['release']=='0'for v in r['regrasp'] if v['repeat']=='0')
    op=[k for k in (root/'光学').rglob(tag+'_active.json')if sha(k)==r['optics']]
    assert len(op)==1 and read(op[0])['compatible']==r['views']
    for sig in (t,r['second']):
        if not sig:continue
        stages=sig['stages']
        assert sum(v['count']for v in stages)==sig['since_turn']
        assert sig['since_turn']+sig['turn_local_start']==sig['total_steps']
        assert sig['peak_stop_N']==max(v['stop_max_N']for v in stages)
        for idx,u in enumerate(sig['peak_finger_F123_N']):
            assert max(v['peak_N'][idx]for v in stages)==u and u+1.e-7>=sig['mean_peak']['100'][idx]
    if r['orientation']and r['orientation']['brakes']:
        k=next(v for v in r['orientation']['frames']if v['source'].get('brake'))
        assert r['common_high_rate']>=k['step']+1920
        assert abs(k['slip_deg']-(k['palm_deg']-k['nut_deg']))<.1
    h=r['hold']
    if h:
        assert h['samples']==23040 and h['rate']==7680 and h['seconds']==3
        assert abs(float(r['final_record']['min_stop'])-h['min_stop_N'])<1.e-6
        for k,v in h['source'].items():
            if k in r['source']:assert r['source'][k]==v
    if r['held_after_retreat']:
        assert r['release_permitted'] and h['observation'] and t['sustained_contact_observation']
        assert h['min_stop_N']>h['combined_upper_N'] and min(h['min_thread_N'],h['min_seal_N'])>0
        assert not any(h['finger_normal_N']+h['flange_N']+[h['hand_cable_rows'],h['positive_flange_rows']])
        assert h['peak_error_N']<.001 and r['withdrawal_z_mm']>0
        if tag[0] in 'AB':assert h['pin_range']==[0,0]
    print(p.stem,r['common_high_rate'],r['release_permitted'],r['held_after_retreat'],round(max(t['peak_finger_F123_N']),3))
if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    records=sorted((root/'终检').glob('*.json'));assert len(records)>=5
    for f in records:check(f)
    for f in (root/'双指几何').glob('*.json'):
        g=read(f)
        assert g['grid']==sha(f.with_suffix('.csv')) and g['code']==sha(here.parent/'并行/双指几何.py')
        with f.with_suffix('.csv').open()as s:assert len(list(csv.DictReader(s)))==sum(x['samples']for x in g['results'])==540
