"""Seal the L delivery source by hashes and keep all new files outside the running campaign."""
import os,json,sys,hashlib,shutil,subprocess,contextlib
from pathlib import Path
W=Path(__file__).resolve().parents[1]
L=W.parent/'L双环境_三指载荷估计与主动卸力'
K=W.parent/'K双环境_实手传动与指根全桥'
T=W/'临时'
SRC=T/'L'
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_bytes())
def save(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix('.tmp'+str(os.getpid()))
    t.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    t.replace(p)
def init():
    base=L/'核验/锁定/L'
    locked=read(base/'lock.json')['source']
    delta=read(L/'交付/源码.json')['变更']
    source={**locked,**delta}
    assert source['finish/evaluate.py']=='bb8784877739fdc4dc9d18025499f176b2170dde09b3b045a4682e23d1c42792'
    for name,h in source.items():
        p=(L/'交付/变更' if name in delta else base/'sim')/name
        f=SRC/name
        if not f.exists():
            assert sha(p)==h and not p.is_symlink()
            f.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(p,f)
        assert sha(f)==h,name
    save(W/'结果/参考版本.json',dict(来源='L交付',清单=sha(L/'交付/源码.json'),
            评分=source['finish/evaluate.py'],工况=sha(L/'baseline.json'),测量=sha(L/'条件/协议.json'),文件=source))
    (SRC/'bin').mkdir(exist_ok=True)
    for p in (base/'sim/bin').glob('hand-*.bvh'):
        if not (SRC/'bin'/p.name).exists():shutil.copyfile(p,SRC/'bin'/p.name)
    print('已核对',len(source),'个文件')
if __name__=='__main__':init()
