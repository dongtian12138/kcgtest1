"""Release only the audit trail. Private mechanical assets, raw camera
frames, local models and binary traces stay outside the portable bundle."""
from 支点 import *
import re,zipfile,subprocess as sp
from 整程复核 import main as validate
from 检验汇报 import stress
def sources(v):
    folder=BASE.parent/v
    files=set()
    for d in [HERE,Q]:
        files.update(q for q in d.iterdir()if q.is_file()and q.suffix in ('.py','.sh','.in','.md','.cjs'))
    for n in ['整程存证.py','实手核验.py','离手保持.py','离手转角.py','开手光学.py','图像复核.py','续到撤手.py','地面回放.py']:
        files.add(HERE.parent/'复握'/n)
    files.add(BASE.parent/'追加顺序.json')
    if read(folder/'统一登记.json').get('charge')=='increment':files.add(HERE/'压紧回读.cpp')
    files.add(BASE.parent/'G11/统一登记.json')
    if (folder/'冷编译比对.json').is_file():
        files.update(BASE.parent/'G13'/n for n in ['统一登记.json','运行差异.patch','预跑说明.md'])
    if 'prior_pilot'in read(folder/'统一登记.json'):files.add(BASE.parent/'G12/统一登记.json')
    files.update(k for d in [BASE,folder,BASE.parent/'G11',BASE.parent/'G12']if d.exists()for k in d.rglob('*') if k.is_file()and k.suffix in ('.json','.csv','.patch','.html','.md'))
    files.update(k for k in OUT.rglob('*')if k.is_file() and k.suffix in ('.json','.csv'))
    assert all(p.resolve()==p and p.is_relative_to(AD)and p.is_file()for p in files)
    for x in files:
        assert not re.search(rb"/(home|Users)/[^/ ]+/|/tmp/codex[-]clipboard|gh[pousr]_[A-Za-z0-9]{20}|github[_]pat[_]",x.read_bytes()),x
    return sorted(files)
def review(version,seen):
    folder=BASE.parent/version
    checks=validate(version)
    assert len(checks)==5 and read(folder/'五组汇总.json')['summary']['live']['held']==sum(checks)
    assert sha(folder/'五组逐例.csv')==read(folder/'五组汇总.json')['table']
    assert len(stress(version))>=6
    if read(folder/"统一登记.json").get("proof_measure")=="stroke_work":
        from 台架同窗反证 import audit
        audit()
    if version=='G14':
        from 起扣与交接 import verify as observed_motion
        observed_motion(version)
        from 传感偏差 import report as offset_test
        assert read(folder/'去皮偏差.json')==offset_test(version)
    if seen:
        for line in (AD/'校验值.sha256').read_text().splitlines():
            expect,rel=line.split('  ',1);f=(AD/rel).resolve()
            assert f.is_relative_to(AD)and sha(f)==expect,rel
        print('archive hashes and result links verified')
def export(v):
    review(v,False)
    title='J599-'+v+'-五组离线核验'
    dest=W/'交付件/同版地面'
    dest.mkdir(exist_ok=True,parents=True)
    path=dest/(title+'.zip');part=path.with_suffix('.partial')
    files=sources(v);rel=Path('验证/同版地面')/v
    docs=f'''# J599 {v} 五组同版验证

打开 [五组验证](五组验证.html) 查看逐次旋进、三指峰值、保持与步长复核。无需网络。

- [试验解释和边界]({rel}/结果.md)
- [逐组逐指结果]({rel}/五组逐例.csv)
- [新旧源码差异]({rel}/运行差异.patch)
- [短段与整程核验说明](程序/辨识/统一闭环/README.md)

校验使用 Python 3.11 或更新版本的标准库。进入本目录执行 `python3 -B 程序/辨识/统一闭环/离线包.py {v} check`。检查内容包括实际同版输入、原始评分与无针机械结果、撤手后 60 秒承载、余量与局部数值敏感性、文件校验值。脚本不会启动物理仿真。

完整高频数据、设备模型、真实硬件、私有模型资源与相机原始帧没有放在本包中。本机仿真程序另外保存。公开页面与本机页面的区别是本机有指向带模型三维轨迹的链接。
'''
    home=BASE.parent/v;hashes=[]
    with zipfile.ZipFile(part,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=7)as z:
        def put(name,data):
            assert Path(name).as_posix()==name and '..'not in Path(name).parts and not Path(name).is_absolute()
            if name!='校验值.sha256':hashes.append(hashlib.sha256(data).hexdigest()+'  '+name+'\n')
            q=zipfile.ZipInfo(title+'/'+name,(1980,1,1,0,0,0));q.external_attr=0o100644<<16
            z.writestr(q,data,compress_type=zipfile.ZIP_DEFLATED,compresslevel=7)
        put('五组验证.html',(home/'五组验证.html').read_bytes())
        put('README.md',docs.encode())
        for f in files:put(f.relative_to(AD).as_posix(),f.read_bytes())
        put('校验值.sha256',''.join(hashes).encode())
    with tempfile.TemporaryDirectory(dir=dest)as d:
        with zipfile.ZipFile(part)as z:
            assert z.testzip()is None and len(set(z.namelist()))==len(files)+3
            z.extractall(d)
        sp.run([sys.executable,'-B','程序/辨识/统一闭环/离线包.py',v,'check'],cwd=Path(d)/title,check=True,
             env={k:x for k,x in os.environ.items()if not k.startswith(('PYTHON','J35_'))})
    part.replace(path);path.with_suffix('.sha256').write_text(sha(path)+'  '+path.name+'\n')
    print(path.name,len(files),path.stat().st_size,sha(path))
if __name__=='__main__':
    assert __debug__
    if sys.argv[2]=='check':review(sys.argv[1],(AD/'校验值.sha256').exists())
    elif sys.argv[2]=='pack':export(sys.argv[1])
    else:raise ValueError('select check or pack')
