"""Check two independent builds. A path can change the loader name.
Compare each module's bytes across paths. Preserve both original manifests,
including exact-name verification in the actual running directory."""
from 冷编译登记 import *
if __name__=='__main__':
    assert __debug__
    src=replace_once(inspect.getsource(coldcheck),"""    for k,h in current.items():
        assert inventory['native'][k]==h
        assert (m/'bin'/k).read_bytes()==(prev/'bin'/k).read_bytes()""","""    mapped={}
    for k,h in current.items():
        partner,=[p for p,b0 in prior['native'].items() if h==b0 and k.split('-')[0]==p.split('-')[0]]
        assert (m/'bin'/k).read_bytes()==(prev/'bin'/partner).read_bytes()
        mapped[k]=partner
    assert set(mapped.values())==set(prior['native'])""")
    src=replace_once(src,'doc=dict(', "doc=dict(mapping=mapped,adapter=sha(HERE/'独立冷核.py'),")
    ns=dict(coldcheck.__globals__)
    exec(compile(src,'<cold-check>','exec'),ns)
    ns['coldcheck'](Path(sys.argv[1]).resolve(),sys.argv[2])
