"""Additional public-record checks: shoulder-/flat-assisted grasp, calibrated
pregrasp, paired normal fallback, and the independent gate/travel receipts."""
from pathlib import Path
import csv,json,hashlib,math
here=Path(__file__).resolve().parent;ev=here.parents[2]/'验证/换抓'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def plates():
    d=ev/'实握载荷'
    def rows(sub,name):
        t=d/sub/'TE_L09.csv';k=read(t.with_suffix('.json'))
        assert k['grid']==sha(t)and k['code']==sha(here/name)
        with t.open()as f:r=list(csv.DictReader(f))
        return k,r
    a,r=rows('转腕','腕角配准.py');b,s=rows('扩展转腕','扩展腕角.py');c,u=rows('双指对槽','双指对槽.py')
    assert a['source']==b['source'] and a['reset']==b['reset'] and a['asset']==b['asset']
    assert a['main']==88 and b['main']==224
    for doc,allrows in ((a,r),(b,s)):
        assert not doc['actuated'] and not doc['scored']
        selected=allrows[:doc['main']]
        assert len(allrows)==doc['expanded']
        for key,info in doc['summary'].items():
            points=[float(pt[key])for pt in selected if pt.get(key)]
            assert len(points)==info['ok']and max(points)==info['best']
    assert c['reference']==a['grid']and c['routine']==a['code']and not c['closed_loop']
    assert len(u)==c['configurations'] and c['solutions']==sum(bool(k.get('ball'))for k in u)
    assert max(float(k['ball'])for k in u if k.get('ball'))==c['max_balanced']['ball']
    assert abs(c['offset_analytic']-math.radians(.5*abs(c['fingers'][1]-c['fingers'][0]))*23.6728/math.sin(math.pi/3))<1.e-9
def check():
    v=ev/'对槽';a=read(v/'传力比较.json');b=read(v/'同姿方案.json');p=read(v/'登记.json')
    assert p['code']==sha(here/'双边复握.py') and not p['scored']
    assert a['program']==b['analysis']==sha(here/'槽边传力.py')
    assert a['registration']==sha(v/'登记.json') and a['shared']==p['shared_min']==88027
    assert len(a['streams'])==8 and all(x['rows']>0 for x in a['streams'].values())
    assert not a['scored']and not b['scored']
    for tag,k in [('baseline','rear'),('paired','pair')]:
        q=a[tag];assert q['audit']==sha(ev/'终检'/('TE_L09_'+k+'.json'))
        r=read(ev/'终检'/('TE_L09_'+k+'.json'))
        stages={i['index']:i for i in r['terminal']['stages']}
        assert r['terminal']['flange_steps']==0 and not r['alarms']and not r['release_permitted']
        assert abs(q['from_first_open_mm']-stages[228]['depth_mm']+stages[213]['depth_mm'])<1e-8
        for key in q['shots']:
            assert abs(max(q['shots'][key]['peak_N'])-max(stages[int(key)]['peak_N']))<1e-5
    original=read(v/'恢复核对.json');assert b['original']==sha(v/'恢复核对.json')
    assert original['same'] and original['program']==sha(here/'握力同姿对照.py')
    assert len(original['streams'])==8 and all(s['rows']==s['old_rows']==s['matched'] and s['original']==s['new']for s in original['streams'].values())
    assert b['code']==sha(here/'同姿量测.py')
    for label,(m,f)in b['cases'].items():
        assert m['before_turn_mm']==a['paired']['before_turn_mm']
        assert not m['alarm'] and m['stop_peak_N']==0 and m['last_decision']['release']=='0'
        assert f['peak']==m['max_fingers_N']and f['over30_s']==0.
        assert abs(m['retained_since_turn_mm']-(m['after_open_mm']-m['before_turn_mm']))<1e-9
        for step in ('223','225'):
            q=m['shots'][step]
            assert abs(q['combined_Nm']-sum(q['normal_Nm']+q['friction_Nm']))<1e-6
        print('TE',label,round(m['retained_since_turn_mm'],6),round(max(f['peak']),3))
    assert b['clock']['registration']==sha(v/'时钟登记.json')
    assert read(v/'时钟登记.json')['code']==sha(here/'载荷时钟.py')
    assert b['clock']['max_command_deg']+b['clock']['reserved_deg']<=b['clock']['allowed_deg']
    assert b['clock']['elapsed']<=b['clock']['time_limit']
    c=read(ev/'恒握/C_L01.json');assert c['registration']==sha(ev/'恒握/登记.json')
    assert read(ev/'恒握/登记.json')['source']==sha(here/'跨型号验握.py')
    assert c['code']==b['code']and c['trial']==sha(here/'偏载实测.py')
    assert c['before']['from_mm']==c['after']['from_mm']and not c['scored']
    assert all(y['peak_stop_N']==0 and y['gate']['release']=='0'for y in [c['before'],c['after']])
    assert c['paired_ran_as_planned']and max(c['loads'][1]['peak'])<max(c['loads'][0]['peak'])
def optics():
    docs=sorted((ev/'双帧回查').glob('*.json'))
    assert len(docs)==7
    for f in docs:
        a=read(f);assert a['code']==sha(here/'两帧法向.py')and a['evaluation_only']
        assert len(a['missing'])==2 and a['matched_both']=='CONSISTENT'
        assert all(u['paired']==u['reference']for u in a['missing'])
    s=read(ev/'定心验证/受载寻键/A_L09.json')
    assert s['code']==sha(here/'受载寻键.py')and not s['scored']
    assert s['screen']['minimum_margin']>=.5 and s['reported']=='DEPTH'
    for t in s['through']:assert t['first']['lower_key_mm']>t['h']>=t['prior']['lower_key_mm']
if __name__=='__main__':
    assert __debug__;plates();check();optics()
