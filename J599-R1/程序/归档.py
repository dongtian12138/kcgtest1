"""Assemble a local portable package. Keep raw studies and external publications outside the distribution."""
from pathlib import Path
import json,zipfile,hashlib,sys,os,tempfile,subprocess as sp,shutil
from 交付核对 import verify
home=Path(__file__).resolve().parents[1]
dest=home/'交付';dest.mkdir(exist_ok=True)
def collect():
    for f in sorted(home.iterdir()):
        if f.is_file() and f.suffix in {'.md','.csv'}:yield f
    yield home/'资料/文件核对.json'
    for folder in ['模型','视图','程序','验证']:
        for f in sorted((home/folder).rglob('*')):
            if not f.is_file() or f.is_symlink() or '__pycache__' in f.parts or f.suffix in ('.tmp','.pyc','.so','.log'):continue
            if f.name.startswith('.') or f.stem.startswith('试算'):continue
            yield f
def main():
    verify()
    zpath=dest/'J599-R1.zip';prefix='J599-R1/'
    files=list(collect())
    hashes={}
    with zipfile.ZipFile(zpath.with_suffix('.tmp'),'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6)as z:
        for f in files:
            key=f.relative_to(home).as_posix()
            assert '..' not in key and f.suffix.lower()!='.pdf'
            z.write(f,prefix+key)
            hashes[key]=hashlib.sha256(f.read_bytes()).hexdigest()
        z.writestr(prefix+'SHA256.json',json.dumps(hashes,ensure_ascii=False,indent=2))
    zpath.with_suffix('.tmp').replace(zpath)
    with tempfile.TemporaryDirectory(prefix='J599-validate-')as folder:
        with zipfile.ZipFile(zpath)as z:
            assert z.testzip() is None
            z.extractall(folder)
        base=Path(folder)/prefix
        for f,h in hashes.items():assert hashlib.sha256((base/f).read_bytes()).hexdigest()==h,f
        env=dict(os.environ);env.pop('PYTHONPATH',None);env['PYTHONDONTWRITEBYTECODE']='1'
        out=[]
        for cmd in [['python3','程序/交付核对.py'],['/usr/bin/python3','模型/check_model.py'],[sys.executable,'模型/check_model.py','--mujoco']]:
            r=sp.run(cmd,cwd=base,text=True,stdout=sp.PIPE,stderr=sp.STDOUT,env=env)
            print(r.stdout,flush=True)
            if r.returncode:raise RuntimeError(cmd)
            out.append(r.stdout)
        (dest/'压缩包见证.txt').write_text('\n'.join(out))
    H=hashlib.sha256(zpath.read_bytes()).hexdigest()
    (dest/'J599-R1.sha256').write_text(H+'  '+zpath.name+'\n')
    print(len(files),zpath.stat().st_size,H,flush=True)
if __name__=='__main__':main()
