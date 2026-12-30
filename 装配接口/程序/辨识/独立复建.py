"""Check a new L installation against the simulation actually tested and
stage only the locally licensed L copies. Never publish a hardware copy."""
from pathlib import Path
import argparse,sys,json,hashlib,shutil,tempfile,csv,os
from 整程 import read,sha,setup

def manifest(d):
    listing={}
    for p in sorted(d.rglob('*')):
        k=p.relative_to(d)
        if set(k.parts)&{'bin','__pycache__','.venv'}:continue
        assert not p.is_symlink()
        if p.is_file():listing[k.as_posix()]=sha(p)
    return listing
def run(project,records,canonical,candidate,dest=None):
    r=read(records/'环境比对.json');models={}
    for v in ('A','B','C','TE'):
        before=canonical/v/'模型'
        copy=candidate/v/'模型'
        orig=manifest(before);new=manifest(copy)
        assert before.resolve()!=copy.resolve()and orig==new
        ref=setup(project,copy,v,'01')
        assert ref['model']==r['models'][v]['model_sha']==orig['model_provenance.json']
        for n in ('编号','导向','量规','惯量','相机'):
            assert (candidate/'核验'/n/(v+{'导向':'_envelope4','相机':'_校准'}.get(n,'')+'.json')).is_file(),(v,n)
        assert sum(1 for f in (copy/'bin').glob('*.so'))>=5
        assert any((copy/'bin').glob('*.bvh'))
        tree=hashlib.sha256(json.dumps(sorted(orig.items()),ensure_ascii=False).encode()).hexdigest()
        models[v]=dict(items=len(orig),source=ref['model'],controller=ref['controller'],checked_tree=tree)
        print(v,len(orig),tree[:16])
    if dest:
        assert not dest.exists() and not dest.is_relative_to(project)
        if shutil.disk_usage(dest.parent).free<302*2**30:raise OSError('300 GiB reserve')
        with tempfile.TemporaryDirectory(dir=dest.parent)as tmp:
            w=Path(tmp)/'models'
            for v in models:
                d=w/v/'模型'
                copied=shutil.copytree(candidate/v/'模型',d,ignore=shutil.ignore_patterns('bin','__pycache__','.venv'))
                q=manifest(copied)
                assert q==manifest(canonical/v/'模型') and not (d/'bin').exists()
                (d.parent/'SHA256SUMS.txt').write_text(''.join(h+'  模型/'+k+'\n'for k,h in q.items()))
            # CLI will reuse these originals rather than skipping their audit.
            shutil.copytree(candidate/'核验/编号',w/'核验/编号')
            (w/'README.md').write_text("""# L 版带线装配模型

仅供本机持有资料者使用，含原项目的控制和手部数据。四个目录分别对应 J599 无针空孔 A、无针装孔 B、128 对 C 及 TE M3.1 满装 TE。A 和 B 是无针状态下带等效线束机械负载的对照。电气接通没有电阻测量。

每个模型包含 L 的实手、线束、轨道与控制程序。未包括预编译库。对外发布的源码及如何用原 L 工程构建和运行，见同级上方工程目录的 [使用说明](../../装配接口/双环境基准.md)。如需新试验，推荐用 `辨识复验.py` 指定新的输出路径，重新生成独立副本。保留本目录作对照。不要改写原 L 研究。

对任一套模型可进入该配置后运行 `sha256sum -c SHA256SUMS.txt`。随附摘要覆盖全部非缓存源文件和模型数据。
""")
            w.rename(dest)
    receipt=dict(models=models,script=sha(Path(__file__)),reference=sha(records/'环境比对.json'),original=sha(project/'辨识/源码.json'),
                 equal_outside_bin=True,second_install_compiled=True)
    (records/'独立复建.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=1)+'\n')
if __name__=='__main__':
    if not __debug__:raise SystemExit('verification requires assertions')
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('project','records','canonical','candidate'):p.add_argument(key,type=Path)
    p.add_argument('--local',type=Path,help='local destination, no public distribution')
    a=p.parse_args();run(a.project.resolve(),a.records.resolve(),a.canonical.resolve(),a.candidate.resolve(),a.local.resolve()if a.local else None)
