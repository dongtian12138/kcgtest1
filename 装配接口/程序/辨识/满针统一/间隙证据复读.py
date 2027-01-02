"""Secondary audit for an inconclusive native geometry bound.
Recheck raw end-of-run loads, mesh bounds and interval witnesses.
Keep the official result and the hold eligibility unchanged."""
from 封存 import trial,reference_rows
from 进度 import *

def inspect_clearance(v,t):
    p,g,o=trial(v,t)
    doc=read(o/'整程.json')
    checker=read(o/'全姿态净空补查.json')
    assert not checker['official'] and checker['grade_unchanged']
    assert checker['reader']==sha(HERE/'全步净空.py')
    assert checker['reference']==sha(o/'整程.json')
    assert checker['native_grade']==doc['original']=='INCOMPLETE'
    assert not doc['short_verified'] and not (o/'保持60秒.json').exists()
    assert [k for k,x in doc['checks'].items() if not x]==['sampled_geometry_clear']
    assert checker['all_physics_poses']==doc['steps']+1
    assert sha(p/'manifest.json')==checker['input'] and sha(p/'result.json')==doc['record']
    files=read(p/'manifest.json')
    assert checker['trajectory']==files['finish/trajectory.csv.poses']
    assert files['clearance.json']==sha(p/'clearance.json')
    cfg=read(p/'clearance.json')
    base=cfg['fixture']
    unresolved={k for k,a in base.items()if a['all_steps_lower_mm']<=0}
    assert unresolved==set(checker['separately_refined'])
    lo=0
    calls={key:0 for key in unresolved}
    lower={k:q['all_steps_lower_mm']if k not in unresolved else float('inf')for k,q in base.items()}
    for chunk in checker['chunks']:
        assert chunk['start']==lo<chunk['end'] and chunk['first_s']<=chunk['last_s']
        lo=chunk['end']
        for key in unresolved:
            a=chunk['info'][key]
            calls[key]+=a['calls']
            lower[key]=min(lower[key],a['lower_mm'])
            assert not a['hits']
    assert lo==checker['all_physics_poses'] and checker['all_links_lower_mm']==min(lower.values())
    for k,r in checker['separately_refined'].items():
        a=base[k]
        assert a==r['before'] and a['all_steps_lower_mm']==a['lower_mm']-a['sample_slack_mm']
        assert r['calls']==calls[k] and lower[k]==r['lower_mm']<=r['upper_mm']
        assert r['collisions']==0
    local=[]
    for f in sorted(o.glob('换抓法兰-*.json')):
        a=read(f)
        assert not a['score']and a['grade_unchanged'] and a['origin']==checker['reference']
        assert a['native_bound_mm']==checker['original_lower_mm']
        u=a['interval_enclosure']
        assert u['boxes']==a['frame_count']-1 and u['within_sample_box_clear']
        assert not any(u['unresolved_steps'])and a['flange_peak_N']==0
        local.append(dict(file=f.name,digest=sha(f),action=a['closest_index'],
                          sampled_mm=min(a['sample_mm']),conditional_interval_mm=min(u['min_lower_bound_mm'])))
    last=doc['steps_7680']
    a=reference_rows(v,t,p/'finish/m2_steps.f64',18,last-23040,last)
    b=reference_rows(v,t,g/'2.f64',22,last-23040,last)
    assert len(a)==len(b)==23040 and np.all(a[:,8]==7680)
    assert np.all(np.abs(b[:,1]*7680-1)<1e-8)and doc['fixture_count']==0
    result=dict(version=v,trial=t,official=doc['original'],official_sha=checker['reference'],grade_unchanged=True,
                secondary_reader=sha(Path(__file__)),geometry=sha(o/'全姿态净空补查.json'),
                native_lower_mm=checker['original_lower_mm'],rechecked_lower_mm=min(lower.values()),
                native_anchors=checker['native_anchors'],audited_poses=lo,calls=calls,local=local,
                last_3s_only=dict(steps=len(a),min_seat_N=float(a[:,10].min()),min_teeth_N=float(a[:,9].min()),
                    min_pairs=int(a[:,13].min()),min_seal_N=float(a[:,14].min()),
                    hand_contact_steps=int(np.any(b[:,[4,10,16]]>0,axis=1).sum()),
                    thread=files['finish/m2_steps.f64'],finger=read(o/'指力口径.json')['channels']['finish']['digest']),
                extended=False)
    write(o/'间隙证据复读.json',result)
    print(result['native_lower_mm'],result['rechecked_lower_mm'],result['last_3s_only'])
if __name__=='__main__':assert __debug__;inspect_clearance(*sys.argv[1:])
