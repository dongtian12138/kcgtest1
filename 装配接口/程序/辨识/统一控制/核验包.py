"""Export and test an offline evidence-only bundle, without the simulator
or camera frames. Require all cross-checks to work after extraction."""
from pathlib import Path
import os,sys,re,zipfile,tempfile,subprocess as sp
from 比对实参 import sha,report,root
here=Path(__file__).resolve().parent
def check(where):
    env={k:v for k,v in os.environ.items()if k not in ('PYTHONPATH','PYTHONHOME')}
    block=Path('程序/辨识/统一控制')
    for k in [['同版离线复核.py'],['同一控制核验.py','V9'],['追加核验.py']]:
        r=sp.run([sys.executable,'-B','-S',block/k[0],*k[1:]],cwd=where,env=env,check=True,stdout=sp.PIPE)
        print(k[0],r.stdout.decode().splitlines()[-1])
    for doc in ['同版装配.md','新增来料复核.md']:
        for t in re.findall(r'\]\(([^)]+)\)',(where/doc).read_text()):
            if t.startswith('https://'):continue
            assert (where/t).resolve().is_relative_to(where)and (where/t).exists(),t
def build(out):
    check(root)
    files=[root/k for k in ['同版装配核验.html','同版装配.md','新增来料复核.md']]
    files.extend(here.parent/'复握'/x for x in ('整程存证.py','全程复证.py'))
    files.extend(k for k in report.rglob('*') if k.suffix in ('.json','.csv'))
    files.extend(k for k in here.iterdir()if k.suffix in ('.md','.py','.cjs','.in'))
    files=sorted(set(files))
    assert all(x.resolve()==x and x.is_relative_to(root) and x.is_file()for x in files)
    top='J599-V10-离线核验';out.mkdir(parents=True,exist_ok=True)
    path=out/(top+'.zip');temp=out/(top+'.partial')
    intro="""# J599 V10 同一控制器的五次地面试验

打开 [同版装配核验](同版装配核验.html) 即可离线查看。选择“V10 新增来料”可看到两次失败与独立的短段对照。在逐抓面板移动滑块，比较腕角、估计转角与螺套实际转角。

- [三组开发来料和版本差异](同版装配.md)
- [新来料、保护触发与相机视野](新增来料复核.md)
- [逐例数据](验证/同版地面/同版逐例.csv)

在本目录内，使用 Python 3.11 以上版本运行 `python3 -B 程序/辨识/统一控制/追加核验.py`。该脚本仅用标准库，检查五次实际输入、执行身份与证据一致性。其他仿真和分析脚本需要原项目环境及独立数据。此包不含硬件模型、原始相机帧或实机控制。重新积分使用单独的地面统一控制仿真包。

本组对象为 J599 S3.0 地面无针空座，使用 32 芯等效线束。主试机械完成 3/3，追加 0/2。原有满针判据没有通过。不能据此确认实机载荷或对更多来料的成功率。
"""
    with zipfile.ZipFile(temp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=8)as archive:
        def add(name,b):
            obj=zipfile.ZipInfo(top+'/'+name,date_time=(1980,1,1,0,0,0))
            obj.external_attr=0o100644<<16
            archive.writestr(obj,b,compress_type=zipfile.ZIP_DEFLATED,compresslevel=8)
        add('README.md',intro.encode())
        add('校验值.sha256',(''.join(sha(f)+'  '+str(f.relative_to(root))+'\n'for f in files)).encode())
        for file in files:add(file.relative_to(root).as_posix(),file.read_bytes())
    with tempfile.TemporaryDirectory(dir=out)as tmp:
        with zipfile.ZipFile(temp)as z:
            assert z.testzip()is None
            z.extractall(tmp)
        folder=Path(tmp)/top
        for f in files:assert sha(folder/f.relative_to(root))==sha(f)
        check(folder)
    temp.replace(path)
    path.with_suffix('.sha256').write_text(sha(path)+'  '+path.name+'\n')
    print(len(files),'verified',sha(path),path.stat().st_size)
if __name__=='__main__':
    assert __debug__;build(Path(sys.argv[1]).resolve())
