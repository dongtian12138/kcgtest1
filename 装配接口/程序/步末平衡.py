"""Add one final contact equilibrium check to a separate, frozen build."""
from pathlib import Path
import os,shutil,json,hashlib,sys
def sha(f):
    with f.open('rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()
def make(a,b):
    a=a.resolve(strict=True);b=b.resolve()
    kernel=Path(__file__).resolve().parents[1]/'模型/步末平衡.hpp'
    assert a.is_dir() and not b.exists() and not b.is_relative_to(a)
    assert shutil.disk_usage(b.parent).free>309*2**30
    original=a/'model_provenance.json';doc=json.loads(original.read_text())
    assert 'guide_envelope'in doc and 'geometry_indices'in doc and doc['control_unchanged']
    assert 'force_balance'not in doc
    shutil.copytree(a,b,ignore=shutil.ignore_patterns('__pycache__','*.so','*.o'))
    for name in ('control','physics','branch','challenge'):
        for x in (b/name).rglob('*'):
            if x.is_file():assert sha(x)==sha(a/x.relative_to(b))
    f=b/'finish/plant.hpp';u=f.read_text()
    assert sha(f)==doc['diff']['finish/plant.hpp']['output']
    p='metal_slip();mj_step2(m,d);';k='    void solve(){'
    assert u.count(p)==u.count(k)==1
    u=u.replace(p,'metal_slip();balanced_step();').replace(k,'    #define J35_FINAL_BALANCE\n'+kernel.read_text()+'\n'+k)
    f.write_text(u)
    doc['diff']['finish/plant.hpp']['output']=sha(f)
    for name,node in doc['diff'].items():
        if node['output']:assert sha(b/name)==node['output'],name
    doc['force_balance']=dict(component='native dense Newton polish of equilibrium residual',source=sha(kernel),base=sha(original),threshold_N=1.e-6,dense_only=True)
    (b/'model_provenance.json').write_text(json.dumps(doc,indent=2,ensure_ascii=False,allow_nan=False))
    print(doc['target'],sha(b/'model_provenance.json'))
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path);p.add_argument('dest',type=Path)
    opt=p.parse_args()
    make(opt.source,opt.dest)
