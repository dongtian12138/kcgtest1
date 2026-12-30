"""Freeze one previously unseen nominal ground input prior to full replay."""
from pathlib import Path
import datetime,sys,csv,hashlib,json,shutil
here=Path(__file__).resolve().parent
v=here.parents[2]/'验证/换抓';o=v/'静置验证/留出来料'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def freeze(e,L):
    m=e/'A/模型';o.mkdir(exist_ok=True,parents=True)
    doc=read(v/'静置验证/地面/整程/A_L01.json')
    assert doc['mechanical_observation'] and not doc['passed']
    b=read(e/'A/build.json')
    assert all(sha(m/k)==u for k,u in b['source'].items())
    assert not (e/'整程/A_L09').exists() and not (v/'地面/整程/A_L09.json').exists()
    with (L/'结果/逐次核验摘要.csv').open(encoding='utf-8-sig')as f:q=next(x[1:4]for x in csv.reader(f)if x[0]=='09')
    assert q==['地面','原条件','1867_uniform_preset']
    r=L/'辨识/运行'/q[0]/q[1]/q[2]
    s=dict(registered=datetime.datetime.now(datetime.timezone.utc).isoformat(),experiment='A_L09',environment=q,from_tray=True,
           source=sha(r/'input.json'),sequence=sha(m/'finish/continuous.cpp'),guard=sha(m/'control/load_guard.hpp'),
           model=sha(m/'model_provenance.json'),build=sha(e/'A/build.json'),evaluator=sha(m/'finish/evaluate.py'),
           preceding=sha(v/'静置验证/地面/整程/A_L01.json'),frozen=True,automatic_repeat=False,total_new_cases=1,script=sha(Path(__file__)),
           criteria='same native checks, report independent pre-existing mechanical rule separately, full traversal and no contact after withdrawal required',
           limitation='unpinned nominally empty J599 on S3 physics, any material sleeve reversal to be reported separately, no physical validation')
    assert s['sequence']==doc['mission']==doc['receipt']['driver']
    assert s['guard']==doc['controller']==doc['receipt']['controller']
    assert s['evaluator']==doc['evaluator']==doc['receipt']['evaluator']
    assert s['model']==doc['model'] and s['build']==read(e/'整程/A_L01-meter/registration.json')['build']
    assert shutil.disk_usage(e).free>322*(1<<30)
    with (o/'A_L09.json').open('x')as f:json.dump(s,f,ensure_ascii=False,indent=1);f.write('\n')
    print('FROZEN',s['experiment'],q,s['sequence'][:18])
if __name__=='__main__':
    assert __debug__;freeze(*map(Path,sys.argv[1:3]))
