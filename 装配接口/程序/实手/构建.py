"""Construct an independent simulation with the user's KCG hand kit (L).
The optional input is an existing, external checkout. No controller changes.
A copy is created next to the requested output and only this copy is run.
"""
from pathlib import Path
import sys,hashlib,json,os,subprocess as sp,tempfile,shutil,argparse
base=Path(__file__).resolve().parents[2]
def sha(f):
    with f.open('rb')as s:return hashlib.file_digest(s,'sha256').hexdigest()
def read(p):return json.loads(p.read_text())
def emit(file,d):file.write_text(json.dumps(d,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def sub(text,a,b,n=1):
    if text.count(a)!=n:raise ValueError(a,text.count(a),n)
    return text.replace(a,b)
def build(src,dst,tag):
    if dst.exists() or dst.is_relative_to(src) or dst.is_relative_to(base):raise FileExistsError(dst)
    if not (src/'data/kit.json').exists():raise ValueError('KCG kit metadata required')
    dst.parent.mkdir(exist_ok=True,parents=True)
    if shutil.disk_usage(dst.parent).free<310*2**30:raise RuntimeError('reserve')
    env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','PYTHONPATH':str(base)+os.pathsep+str(base/'程序')}
    with tempfile.TemporaryDirectory(dir=dst.parent)as tmp:
        t=Path(tmp);scripts=t/'程序';scripts.mkdir()
        (t/'模型').symlink_to(base/'模型',target_is_directory=True)
        # The L and B4 builders must generate different call signatures.
        # Specialize four copied source files, preserving B4 file identities.
        delta={}
        def save(f,text):
            x=base/f;y=t/f
            y.write_text(text);delta[f]=[sha(x),sha(y)]
        x=(base/'构建副本.py').read_text()
        x=sub(x,'    void solve(){','    void solve(bool compact){',4)
        x=sub(x,"        if base.nq==24:\n            from 几何编号 import install", """        if base.nq!=30:raise ValueError('expected the L four-bar transmission')
        if base.nq==30:
            from 几何编号 import install""")
        x=sub(x,'            install_geometry_indices(d)', '''            install_geometry_indices(d)
            swap(d/'physics/empty.hpp','model->ngeom != model->nmesh+1 || model->ngeom>=1024',
                 f'model->ngeom != {fresh.ngeom} || model->nmesh != {fresh.nmesh}')''')
        save('构建副本.py',x)
        y=(base/'几何编号.py').read_text();y=sub(y,'kind[224]','kind[1024]',2)
        y=sub(y,"    assert 'std::vector<int> tip;'", """    t=t.replace('b.tip[a]','b.tip.at(a)').replace('b.tip[g]','b.tip.at(g)')
    assert 'std::vector<int> tip;'""")
        save('几何编号.py',y)
        z=(base/'程序/分离复查.py').read_text()
        z=sub(z,'expect(0x454e4401);','expect(0x4a424433);')
        save('程序/分离复查.py',z)
        z=(base/'程序/步末平衡.py').read_text()
        z=sub(z,'    void solve(){','    void solve(bool compact){')
        save('程序/步末平衡.py',z)
        def call(f,*a):
            sp.run([sys.executable,'-Bu',str(f),*map(str,a)],env=env,cwd=t,check=True)
        p,q,r,b=[t/k for k in ('plain','contact','pilot','release')]
        call(t/'构建副本.py',src,p,'--model',tag,'--slip',64)
        doc=read(p/'model_provenance.json')
        # The base module owns the physical parts, the local adapter owns the
        # observation indexing. Keep both SHA values explicit.
        doc['geometry_indices']['source']=sha(t/'几何编号.py')
        doc['kit_bridge']=dict(script=sha(Path(__file__)),specializations=delta)
        emit(p/'model_provenance.json',doc)
        call(t/'程序/分离复查.py',p,q)
        call(base/'程序/导向包络.py',q,r,'--div',4)
        call(t/'程序/步末平衡.py',r,b)
        final=read(b/'model_provenance.json')
        assert final['source_nq']==30 and final['metal_pairs']==(128 if tag in ('C','TE')else 0)
        assert final['control_unchanged'] and final['force_balance']['source']==sha(base/'模型/步末平衡.hpp')
        assert final['geometry_indices']['source']==sha(t/'几何编号.py')
        for k in ('control','challenge','branch'):
            for f in (src/k).rglob('*'):
                if f.suffix in ('.py','.cpp','.hpp'):assert sha(f)==sha(b/f.relative_to(src))
        assert 'tip['not in (b/'physics/contact.hpp').read_text() and 'kind['not in (b/'physics/bars.hpp').read_text()
        assert 'tip['not in (b/'finish/plant.hpp').read_text()
        for k in ('physics/kit.hpp','physics/kit_constants.hpp','physics/root_bridge.hpp','physics/rod.hpp','data/kit.json','settings.toml'):
            assert sha(b/k)==sha(src/k),k
        for name,entry in final['diff'].items():
            if entry['output']:assert sha(b/name)==entry['output']
        (t/'模型').unlink()
        b.rename(dst)
        print(tag,sha(dst/'model_provenance.json'),flush=True)
if __name__=='__main__':
    if not __debug__:raise SystemExit('use Python without -O')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path);p.add_argument('dest',type=Path)
    p.add_argument('--model',choices=['A','B','C','TE'],required=True)
    a=p.parse_args();build(a.source.resolve(strict=True),a.dest.resolve(),a.model)
