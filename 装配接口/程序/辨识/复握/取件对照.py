"""Prefix comparison of three fresh, same-input J599 trials. Compare all
received channels before each intervention, not a splice of partial trials.
No data here is passed back into a running model or a control action."""
import numpy as np
import csv,json,hashlib,sys,math,ast
from pathlib import Path
here=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def table(p):
    with p.open()as f:return list(csv.DictReader(f))
def record(root,tag):
    trial=root/'整程'/tag;d=trial/'pickup';s=read(d/'prefix.json');y=s['observations'];inp=read(trial/'input.json')
    g=read(trial.parent/(tag+'-meter')/'registration.json')
    assert not any(inp[k]for k in ['reuse','branch','from_grasp','parent','entry_only','pickup_only'])
    for k in ['depth.npz','coordinates.npz','history.csv','prefix.json']:
        assert sha(d/k)==read(d/'index.json')[k]
    a={t['stage']:t for t in table(d/'history.csv')}
    return dict(case=tag,version=root.name,receipt=sha(trial.parent/(tag+'-meter')/'registration.json'),
        configuration=sha(trial/'input.json'),sensor=g['changes'].get('twin/proof.py',inp['source']['twin/proof.py']),
        prefix=sha(d/'prefix.json'),kinematics=sha(d/'coordinates.npz'),frames=sha(d/'depth.npz'),history=sha(d/'history.csv'),
        stage=s['status'],optical=y['proof_optical'],proprioception=y['proof_encoder'],legacy=y.get('proof_legacy'),
        correction=y['open_hand'],target=y['target'],preload=y['preload_choice']['command_rad'],
        after_correction_offset_mm=[float(a.get('capture_offset',a['capture1'])[k])for k in ['x','y']],
        before_offset_mm=[float(a['capture1'][k])for k in ['x','y']],grip_inclination_deg=float(a['grip']['tilt']),
        proof_inclination_deg=float(a['weigh']['tilt']),observed_motion=y['proof_retention'],arm_lift_mm=y['proof_hand'],
        measured_motion_mm=float(a['weigh']['world_z'])-float(a['grip']['world_z']))
def compare(a,b,tag,until):
    pa,pb=[p/'整程'/tag for p in [a,b]]
    A,B=[read(f/'input.json')for f in [pa,pb]]
    assert A.keys()==B.keys() and [k for k in A if A[k]!=B[k]]==['source']
    names=A['source'].keys()
    assert names==B['source'].keys() and [k for k in names if A['source'][k]!=B['source'][k]]==['twin/proof.py']
    for name in ['wire_contact.json','harness.json']:assert sha(pa/name)==sha(pb/name)
    q,w=[table(p/'pickup/history.csv')for p in (pa,pb)]
    end=next(i for i,k in enumerate(q)if k['stage']==until)+1
    assert end==next(i for i,k in enumerate(w)if k['stage']==until)+1
    without=lambda rows:[{k:t for k,t in a.items()if k!='wall'}for a in rows[:end]]
    assert without(q)==without(w)
    through=float(q[end-1]['end_s'])
    frames=[u['name']for u in read(pa/'pickup/prefix.json')['frames'] if u['time_s']<=through+1.e-7]
    pose={};images={}
    def match(x,y):
        assert x.shape==y.shape and x.dtype==y.dtype and x.tobytes()==y.tobytes()
        return hashlib.sha256(x.tobytes()).hexdigest()
    with np.load(pa/'pickup/coordinates.npz')as x,np.load(pb/'pickup/coordinates.npz')as y:
        for i in range(end):
            k='stage_'+str(i);pose[k]=match(x[k],y[k])
    with np.load(pa/'pickup/depth.npz')as x,np.load(pb/'pickup/depth.npz')as y:
        for n in frames:
            for t in ['z','rays','matrix']:
                k=n+'_'+t;images[k]=match(x[k],y[k])
    return dict(through=until,seconds=through,steps=round(through*1920),stages=pose,images=images,
        identical_input_except='twin/proof.py',same_gravity_harness_contact=True,earlier=a.name,later=b.name)
def archive(d,v):
    tag='A_L09';scenarios=[d/(k+'整程')for k in ['静置','投影','定心']]
    first,second,latest=scenarios
    lines=[record(x,tag)for x in scenarios]
    a=compare(first,second,tag,'picture_proof');b=compare(second,latest,tag,'capture1')
    item=read(second/'整程'/tag/'start/screen.json')
    original=read(v/'静置验证/留出来料/A_L09.json')
    frozen=read(v/'静置验证/地面/整程/A_L09.json')
    assert original['sequence']==frozen['mission'] and original['guard']==frozen['controller']
    assert original['evaluator']==frozen['evaluator']and original['model']==frozen['model']
    assert lines[0]['stage']=='LIFT_A_BACK'and lines[1]['stage']=='READY'
    assert lines[0]['optical']=='A_BACK'and lines[1]['legacy']['reason']=='A_BACK'
    assert lines[0]['preload']==lines[1]['preload']
    assert item['report']['result']==read(second/'整程'/tag/'result.json')['reason']
    tests=[ast.literal_eval((d/'路径读数.log').read_text().splitlines()[1])]
    assert tests[0][-1]['checked']==item['report']['checked'] and all(x['result']==item['report']['result']for x in tests[0])
    geometry=[]
    for k in (d/'筛路径.log').read_text().splitlines():
        u=k[k.find('{'):k.rfind('}')+1]
        if u:
            x=ast.literal_eval(u)
            geometry.append(dict(timing=ast.literal_eval(k[:k.find(']')+1]),report={m:r for m,r in x.items()if 'joint_deg'not in m}))
    result=dict(code=sha(Path(__file__)),origin=sha(v/'静置验证/留出来料/A_L09.json'),scored=False,profiles=lines,
                common=[a,b],reserved=item['report'],elbow_screen=tests[0],collision_reproduction=geometry)
    path=v/'抓取对照';path.mkdir(exist_ok=True,parents=True)
    (path/'A_L09.json').write_text(json.dumps(result,indent=1,ensure_ascii=False,allow_nan=False)+'\n')
    print([(u['steps'],len(u['stages']),len(u['images']))for u in [a,b]],[(i['stage'],round(i['grip_inclination_deg'],3))for i in lines])
if __name__=='__main__':
    assert __debug__;archive(*[Path(i).resolve()for i in sys.argv[1:3]])
