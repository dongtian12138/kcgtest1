"""Read the delivered settings through the original profile expansion.
TOML uses partial settings; the actual input record includes defaults."""
from 公用 import *
from 台位 import target,environment
def expanded(m,profile):
    x=sp.check_output([sys.executable,'-B','-c',"""import main,profiles,json,sys
from pathlib import Path
q,table=main.plan(Path(sys.argv[1]))
q['seek']['contact_recovery']=1.
q['seek']=profiles.validate(q['seek'])
print(json.dumps([q,table],allow_nan=False))
""",str(profile)],env=clean_env(),cwd=m,text=True)
    return json.loads(x)
def checkrun(v,t,complete=False):
    m=cmodel(v);u,g,o=paths(v,t);r,txt,case,old=target(v,t);p=o/'设定.toml'
    assert txt==p.read_text() and sha(p)==r['recipe']
    original=read(o/'登记.json')
    assert all(original[k]==x for k,x in r.items())and read(g/'registration.json')==original
    expected,table=expanded(m,p)
    a=read(u/'input.json')
    assert a['settings']==expected and a['scene']==r['scene']
    assert a['policy']=='L' and a['sub']==4 and not any(a[k]for k in ['entry_only','pickup_only','branch','parent','reuse','from_grasp'])
    assert all(sha(m/k)==digest for k,digest in a['source'].items())
    assert read(u/'harness.json')==read(old/'harness.json')
    h=read(u/'harness.json');assert h['core_count']==32 and h['nodes']==33 and h['bridge_hz']==1000
    spec0=read(O/v/'定版.json')
    assert r['controller']==spec0['assembly']['finish/continuous.cpp']
    a0=canonical({k:expected[k]for k in ('seek','turn')})
    if v=='P01'and r['quality']=='原条件':assert a0==read(V/'统一登记.json')['expanded']
    y=u/'finish/request.json'
    if y.exists():
        real=read(y)
        binary,=[d for n,d in spec0['compiled'].items()if n.startswith('continuous-')]
        assert real['lib']==binary and real['sub']==4 and real['insert']==15
        assert 'resume_index'not in real and 'resume_sha'not in real
        assert real['model']==sha(m/'finish/socket.bin')
        assert real['actions']==table and sha(u/'start/carry.npz')==real['initial']
    doc=dict(fresh=True,trial=t,raw=sha(u/'input.json'),source=sha(p),run=sha(o/'登记.json'),conditions=r['scene'],cell=r['task'],
        config=a0,settings=expected,table=canonical(table),count=len(table),program=spec0['root'],lab=r['lab'],quality=r['quality'],
        compiled=spec0['compiled'],script=sha(Path(__file__)),harness=sha(u/'harness.json'),wires=sha(u/'wire_contact.json'),
        model=sha(m/'model_provenance.json'),observed_schedule=y.exists(),geometry=sha(m/'data/grasp.xml'),actuator=r['guard'])
    if complete:
        assert (u/'manifest.json').is_file()
        doc.update(manifest=sha(u/'manifest.json'),result=sha(u/'result.json'),grade=read(u/'result.json')['outcome'])
        write(o/'实际装载.json',doc)
    print(t,'actual control',a0[:16],len(table),'plan',doc['table'][:16],y.exists(),flush=True)
    return doc
if __name__=='__main__':assert __debug__;checkrun(sys.argv[1],sys.argv[2],'close'in sys.argv)
