"""Compare a fresh CLI smoke run with its production counterpart, including
the complete full-rate streams and the independent browser payload."""
from pathlib import Path
import csv,json,hashlib,sys,argparse
from 整程 import read,sha,base

def run(primary,viewer,again,proof):
    tag=primary.name
    assert tag=='C_L09'
    secondary=again/'原始'/tag
    roots=[primary,secondary];traces=[p.with_name(tag+'-meter')for p in roots]
    sample=[read(p/'manifest.json')for p in roots]
    for a,b in zip(roots,sample):
        for item,v in b.items():assert sha(a/item)==v
    u,v=sample;assert u.keys()==v.keys()
    delta=sorted(n for n in u if u[n]!=v[n])
    assert set(delta)<={'pickup/history.csv','pickup/identity.json','pickup/index.json','pickup/prefix.json'}
    def clean(d):
        with (d/'pickup/history.csv').open()as h:
            y=list(csv.DictReader(h))
        for row in y:row.pop('wall')
        x=read(d/'pickup/identity.json');x.pop('binary')
        t=read(d/'pickup/prefix.json');t.pop('seconds')
        for name,v in read(d/'pickup/index.json').items():assert sha(d/'pickup'/name)==v
        return y,x,t
    assert clean(primary)==clean(secondary)
    assert sha(traces[0]/'0.f64')==sha(traces[1]/'0.f64')
    pressure=None
    if (proof/'全程止推'/(tag+'.json')).is_file():
        pressure=sha(traces[0]/'bearing.f64')
        assert pressure==sha(traces[1]/'bearing.f64')
        assert pressure==read(proof/'全程止推'/(tag+'.json'))['trace']==read(again/'核验/全程止推'/(tag+'.json'))['trace']

    # Compare decoded data and clip. The receipts must still identify
    # their own launches even when all samples are byte-identical.
    probes=[]
    for v,r,p in zip([viewer,again/'回放'],roots,[proof,again/'核验']):
        t=json.loads((v/'回放数据'/(tag+'.js')).read_text().split('=',1)[1].strip(' ;\n'))
        k=read(p/'整程'/(tag+'.json'))
        assert t['data'].pop('sha')==sha(r/'manifest.json')
        assert t['data'].pop('evidence')==k['retained']
        probes.append(t)
    assert probes[0]==probes[1]
    checks=['合力面','传感','分离','峰值指面','逐帧指面']
    for item in checks:assert read(proof/item/(tag+'.json'))==read(again/'核验'/item/(tag+'.json'))
    ref=read(proof/'整程'/(tag+'.json'))
    new=read(again/'核验/整程'/(tag+'.json'))
    for key in ('receipt','retained'):
        ref.pop(key);new.pop(key)
    assert ref==new
    data=dict(test=tag,case_outcome=ref['grade'],decision=ref['reason'],matched_file_count=len(u)-len(delta),
         other_files=delta,excluded_metadata=['wall','binary','seconds','dependent digests'],
         same_bearing_stream=pressure,exact_full_sensor_rows=ref['steps'],same_clip=True,aligned_diagnostics=checks,
         launchers=[sha(base/'辨识复验.py'),sha(base/'程序/辨识/整程.py')],script=sha(Path(__file__)),
         input=sha(primary/'input.json'),output=sha(primary/'result.json'),manifests=[sha(r/'manifest.json')for r in roots],
         observations=sha(traces[0]/'0.f64'),resultant=ref['forces']['峰N'])
    (proof/'入口复验.json').write_text(json.dumps(data,ensure_ascii=False,indent=1)+'\n')
    print(tag,data['matched_file_count'],len(u),data['exact_full_sensor_rows'],data['decision'])
if __name__=='__main__':
    if not __debug__:raise SystemExit('checks must be enabled')
    args=argparse.ArgumentParser(description=__doc__)
    for n in ('primary','viewer','again','proof'):args.add_argument(n,type=Path)
    run(*vars(args.parse_args()).values())
