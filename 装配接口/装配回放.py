"""Rebuild the interactive native L environment and its per-case payloads
using only the user's own L project and new verified connector motion."""
from pathlib import Path
import argparse,json,os,shutil,sys,subprocess as sp
from 辨识复验 import call,read,sha,root,audit
tools=root/'程序/辨识/回放'
def build(L,path,assets,mount_source=None):
    if path.is_relative_to(L)or path.is_relative_to(root):raise ValueError('use a separate output area')
    ev=path/'核验';v=path/'回放';tapes=path/'记录'
    if not ev.is_dir():raise FileNotFoundError(ev)
    records=sorted((ev/'整程').glob('*.json'))
    if not records:raise ValueError('No checked trial. Use 辨识复验.py --case first.')
    if shutil.disk_usage(path).free<302*2**30:raise OSError('300 GiB reserve')
    models={read(f)['variant']for f in records}
    assert models<=set(('A','B','C','TE'))
    for key in sorted(models):
        a=audit(L,path/key/'模型',key,path)
        assert all(d['model']==a['model']for f in records for d in [read(f)]if d['variant']==key)
    v.mkdir(exist_ok=True,parents=True)
    for f in records:
        call(tools/'导帧.py',L,path,tapes,ev,v,'--case',f.stem)
    call(tools/'导帧.py',L,path,tapes,ev,v,'--index')
    call(tools/'硬件.py',L,path,v,'--evidence',ev/'场景来源.json','--variants',*sorted(models))
    if assets is not None:assets=['--assets',assets]
    else:assets=[]
    if mount_source is not None:assets+=['--mount-source',mount_source]
    call(tools/'构建.py',L,v,'--stamp',ev/'场景构建.json',*assets)
    call(tools/'出线复核.py',L,v,ev,tapes,'--subset')
    call(tools/'安装核对.py',v,ev,'--all')
    for f in records:
        model=path/read(f)['variant']/'模型';raw=path/'原始'/f.stem
        call(tools/'腕座视野.py',model,raw,v,ev)
        call(tools/'腕座净空.py',model,raw,v,ev)
    call(tools/'汇总.py',L,ev,tapes,'--viewer',v)
    print(v/'装配对照.html')
if __name__=='__main__':
    if not __debug__:raise SystemExit('run with checks enabled')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('project',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--assets',type=Path,help='path to node_modules containing three and esbuild')
    p.add_argument('--mount-source',type=Path,help='Path to the original robot-side J surfaces.npz')
    d=p.parse_args();build(d.project.resolve(strict=True),d.out.resolve(strict=True),d.assets.resolve(strict=True)if d.assets else None,d.mount_source.resolve(strict=True)if d.mount_source else None)
