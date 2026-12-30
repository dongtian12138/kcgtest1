"""Offline verification of paired windows. The published artefacts carry
hashes of the local raw signals. Reconstructing raw histories requires the
local calibrated hand, L environment, incoming cases and corresponding builds.
"""
from pathlib import Path
import json,csv,hashlib,sys,math
here=Path(__file__).resolve().parent;ad=here.parents[2];root=ad/'验证/换抓'
def sha(f):
    with f.open('rb')as fp:return hashlib.file_digest(fp,'sha256').hexdigest()
def read(f):return json.loads(f.read_text())
def load(f):return read(root/f)
def audit():
    for name,n in [('C_L01',83099),('TE_L09',80347)]:
        case=load(f'同起点/参照/{name}.json')
        assert case['steps']==n and case['expected']['current']=='1'
        assert sha(ad/'验证/L定版/保持起点'/(name+'.json'))==case['evidence']
        for p in (root/'同起点').glob(name+'_*json'):
            if p.name.endswith('开手前.json'):continue
            h=read(p)
            assert h['first_vote']==case['expected'] and not h['pass_claimed']
            assert h['streams']=={k:v['hash']for k,v in case['streams'].items()} and len(h['streams'])==7
            assert h['physics_steps']==case['steps'] and h['code']==sha(here/'同起点.py')
    a=load('同起点/C_L01_开手前.json');assert a['steps']==90779 and a['streams']['trace.csv.guard']['rows']==2836
    b=load('同起点/同一开手读取.json');assert b['from_open']==73765 and len(b['streams'])==7
    assert b['streams']['2.f64']['restart']['count']==b['from_open']
    total=0
    for p in (root/'逐片').glob('*.json'):
        rec=read(p);assert rec['columns']==sha(p.with_suffix('.csv'))
        with p.with_suffix('.csv').open()as fp:rows=list(csv.DictReader(fp))
        assert rec['rows']==len(rows)==len(rec['witness']['steps'])
        for k,s in rec['metrics'].items():assert s==sum(int(x[k])for x in rows)
        assert rec['metrics']['cross_gpu']>0 and rec['metrics']['audit_gpu']>0
        total+=len(rows)
    assert total>=460
    for p in (root/'几何').glob('*.json'):
        rec=read(p)
        assert rec['source']==sha(p.with_suffix('.csv')) and rec['script']==sha(here.parent/'接触锥复核.py')
        assert rec['geometry']['code']==sha(here.parent/'落点筛选.py')
        if 'source_crlf'in rec:
            assert rec['source_crlf']==hashlib.sha256(p.with_suffix('.csv').read_bytes().replace(b'\n',b'\r\n')).hexdigest()
        assert sum(y['count'] for y in rec['groups'])==1470
        for q in rec['checks']:
            for k in ['max15','max26','max30','balanced26']:
                if q.get(k):
                    v=q[k]
                    assert v['min_cone_projection']>0 and v['solver_Nm']<=v['corrected_bound_Nm']+1.e-6
                    assert abs(v['axial_credit_Nm']+v['ring_Nm']-v['solver_Nm'])<1.e-8
    for p in (root/'多点').glob('*.json'):
        if p.name.endswith('_单件距离.json'):
            r=read(p)
            assert r['work']==sha(here/'局部实体.py') and r['worker']==sha(here.parent/'读实体.py')
            assert r['case']=='TE_L25' and len(r['distances'])==8
            x=next(t for t in r['distances']if t['label']=='normal' and t['step']==1478978)
            assert all(x['distances'][k]['distance_mm']==0. for k in ('p0058','p0059'))
            assert x['normal_N']>70 and 31<x['resultant_N']<32
            continue
        r=read(p);assert r['program']==sha(here/'多点载荷.py')
        for q in r['results']:
            f=q['positions']
            assert abs(sum(float(x['normal_N'])for x in f)-q['sum_normal_N'])<1.e-8
            assert abs(math.hypot(*(sum(float(x[k])for x in f)for k in ['fx_N','fy_N','fz_N']))-q['net_N'])<1.e-8
    cases=[]
    for p in sorted((root/'动作').glob('*.json')):
        r=read(p)
        assert r['scored']is False and r['code']==sha(here/'判读.py')
        if r['first']==r['provenance']['at']:
            src=load('同起点/参照/'+r['case']+'.json')
            assert r['shared']=={k:v['hash']for k,v in src['streams'].items()}
            assert r['votes'][0]==src['expected']
        v=r['turn']
        if v:
            assert abs(v['lead_mm']-v['spin_deg']*7.62/360.)<1.e-10
            if v['window']==768:
                assert abs(sum(v['torque_at_100ms_F123_Nm'])-v['peak_100ms_Nm'])<1.e-8
                assert all(x>=y-1.e-9 for x,y in zip(v['forces_F123_peak_N'],v['forces_F123_100ms_N']))
            if v['authorized'] is not None:
                assert v['authorized']==bool(int(next(w['current']for w in r['votes']if int(w['turn'])==v['index'])))
        cases.append(r)
    return cases
if __name__=='__main__':
    if not __debug__:raise SystemExit('requires enabled assertions')
    for r in audit():
        print(r['case'],r['mode'],r['returned']['decision'],r['turn'] and (r['turn']['spin_deg'],r['turn']['feed_mm'],r['turn']['authorized'],r['turn']['stop_max_N']))
