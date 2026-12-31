"""Audit the closed runs once the clearance check also builds early/spans.
The compiler's path keys change; only exact copies of registered objects
of the same kind qualify. Every original pathname must still be present.
No change to motion, native verification or outcome computation."""
from pathlib import Path
import sys
from 同参核查 import (procedure,read,sha,hashes,native,observe,inspect_trial,inputs,dirs,TAGS)
def after_clearance(m,expected):
    actual=hashes(m)
    assert set(actual)==set(expected) and all(actual[k]==expected[k]for k in expected if k!='native')
    before=expected['native'];after=actual['native'];aliases={}
    assert all(after.get(k)==h for k,h in before.items())
    for k in sorted(set(after)-set(before)):
        kind=k.split('-',1)[0]
        assert kind in ('continuous','early','spans')and k.endswith('.so')
        old,=[n for n,h in before.items()if h==after[k] and n.split('-',1)[0]==kind]
        a=m/'bin'/k;b=m/'bin'/old
        assert a.is_file()and b.is_file()and not a.is_symlink()and not b.is_symlink()
        assert a.read_bytes()==b.read_bytes()
        aliases[k]=old
    assert set(before.values())==set(after.values())
    return dict(catalog_at_registration=before,current=after,extra_names=aliases,exactly_equal_names=not aliases,
        exactly_equal_binary_contents=True,extension=sha(Path(__file__)),base=sha(Path(__file__).with_name('同参核查.py')))
def run(L,z,v,tag,job):
    assert v=='V8'and tag in TAGS and job in ('check','verify','evidence')
    d,g,e,out=dirs(z);t=e/'整程'/tag;old=z/'构建/A/模型'
    ident=procedure(inspect_trial,runtime=after_clearance)
    paired=procedure(inputs,inspect_trial=ident,runtime=after_clearance)
    before=[sha(t/k)for k in ('manifest.json','result.json')]
    if job=='verify':procedure(native.verify,validate_trial=ident)(L,z,e,tag)
    elif job=='evidence':procedure(observe.evidence,inputs=paired)(L,z,e,tag,out/'地面')
    else:print(paired(L,old,e/'A/模型',t)[1]['compiled_binaries']['extra_names'])
    assert before==[sha(t/k)for k in ('manifest.json','result.json')]
if __name__=='__main__':assert __debug__;run(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve(),*sys.argv[3:])
