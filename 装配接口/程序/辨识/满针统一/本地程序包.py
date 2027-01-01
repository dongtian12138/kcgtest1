"""Export the user's frozen local simulator separately from GitHub.
No manufacturing data, raw camera images or payloads are staged in Git.
Only the launcher, hashes, documentation and validation code are tracked."""
from 公用 import *
from 台位 import configuration,item
from 展开核查 import expanded
import tempfile,zipfile

def root(v):return W/'交付件/满针统一'/v
def title(v):return 'J599-S5-C-'+v+'-双环境仿真'
def files(v):
    src=cmodel(v);doc=spec(v);base=doc['assembly']
    from 压力版本 import check as check_numeric
    assert doc['model']=='S5-C' and check_numeric(doc) in ('published','balance_after_limit')
    assert all(doc['assembly'][k]==doc['original'][k]for k in
        ['finish/evaluate.py','main.py','finish/socket.bin','finish/plant.hpp','physics/rod.hpp','physics/orbit.hpp'])
    bundle={};cases={};cache={}
    for k,h in sorted(base.items()):
        if k=='finish/overlap.o':continue
        f=src/k
        assert f.is_file() and not f.is_symlink() and f.resolve()==f and f.is_relative_to(src)
        assert f.suffix not in ('.tmp','.log','.so','.o','.pyc','.pyz','.bvh','.jpg','.jpeg','.png')
        raw=f.read_bytes();assert hashlib.sha256(raw).hexdigest()==h
        bundle['模型/'+k]=raw
    originals=read(L/'baseline.json')['cases']
    for r in read(O/v/'配对条件.json')['matrix']:
        name=r['label'];lab,quality,key,folder,old=item(name)
        assert r['harness']==sha(folder/'harness.json')and r['baseline']==sha(folder/'input.json')
        c=originals[key];recipe=configuration(v,name).encode()
        bundle['条件/'+name+'.toml']=recipe
        digest=hashlib.sha256(recipe).hexdigest()
        if digest not in cache:
            with tempfile.TemporaryDirectory(dir=D/v)as work:
                temp=Path(work)/'profile.toml';temp.write_bytes(recipe)
                full,rows=expanded(src,temp)
                cache[digest]=(hashlib.sha256(json.dumps([full,rows],sort_keys=True,ensure_ascii=False).encode()).hexdigest(),len(rows))
        h,n=cache[digest]
        cases[name]=dict(scene=old['scene'],orbit=lab=='轨道',id=c['id'],supply=c['supply'],settings=digest,count=n,expanded=h,
            quality=quality,cell=tomllib.loads(recipe.decode())['cell'])
    for j in range(1,33,4):
        for k in (j,j+1):
            pair=[cases[f'C_L{x:02d}']for x in (k,k+2)]
            assert pair[0]['expanded']==pair[1]['expanded'] and pair[0]['settings']==pair[1]['settings']
    # Validate the launcher against every actually registered trial.
    # A tray run in one lab cannot count as the other lab's result.
    from 独立供件验证 import profiles
    from 台位 import target
    for tag,prop in profiles(v).items():
        original=cases[prop['template']]
        meta,txt,part,_=target(v,tag)
        assert hashlib.sha256(txt.encode()).hexdigest()==original['settings']==prop['settings']
        assert meta['scene']==dict(original['scene'],id=part['id'])==prop['scene']
        assert part['supply']==original['supply'] and part['id']!=original['id']
        cases[tag]=dict(original,scene=meta['scene'],id=part['id'],external_to_L=True,template=prop['template'])
        bundle['条件/'+tag+'.toml']=txt.encode()
    registry=sorted((O/v/'记录').glob('C_[LH]??/登记.json'))
    assert registry
    for path in registry:
        a=read(path);key=path.parent.name
        assert a['experiment']==key and a['program']==doc['root']
        assert a['controller']==base['finish/continuous.cpp'] and a['guard']==base['control/load_guard.hpp']
        assert a['recipe']==cases[key]['settings'] and a['scene']==cases[key]['scene']
        assert a['recipe']==sha(path.with_name('设定.toml'))

    record=dict(version=v,model=doc['model'],policy='L',driver=base['finish/continuous.cpp'],supervisor=base['control/load_guard.hpp'],
        score=base['finish/evaluate.py'],root=doc['root'],targets='simulation only',compiler=doc['compiler'],cases=cases,
        frozen_release=sha(O/v/'定版.json'),pressure=doc.get('pressure_solver'))
    bundle['实验.json']=(json.dumps(record,ensure_ascii=False,indent=1)+'\n').encode()
    for name in ('环境入口.py','独立运行.py'):bundle[name]=(HERE/name).read_bytes()
    bundle['腕座.js']=(W/'交付件/校正双环境/回放数据/腕座.js').read_bytes()
    solver_note='本版在原内层 640 次压力迭代仍未收敛时，使用同一平衡修正继续求解，残差标准不变。'if doc.get('pressure_solver')else '保留发布时的压力求解过程。'
    extra_note='另有 C_H01 至 C_H04 四组预登记来料及噪声条件，单独核验，不计入原 L 成绩。' if 'C_H01' in cases else ''
    guide=f"""# J599 第五版满针双环境仿真 {v}

仅限仿真。{solver_note}程序包含本机模型副本、冻结的控制源、腕部转接件遮挡几何、场景参数和传感器设定。模型的机械接触件数量为 128 对，线束为 32 芯等效模型。场景菜单包含原 L 配对条件。{extra_note}实际跑过的条件以另附验证记录为准。

## 使用

本机验证环境为 Linux x86-64、Python 3.12、MuJoCo 3.3.7、C++17、CUDA 和 NVIDIA sm_86。依赖清单见 模型/requirements.txt。解压后打开此文件所在目录。输入检查无需安装物理仿真依赖。

```sh
python3 -B 独立运行.py check
python3 -B 独立运行.py build
python3 -B 独立运行.py plan C_L01
python3 -B 独立运行.py plan C_L03
python3 -B 独立运行.py run C_L01 --out ../ground
python3 -B 独立运行.py run C_L03 --out ../orbit
```

每次 run 要求新的输出目录。进程直接从托盘运行，结束后自动执行原生检查。使用者指定的磁盘保留量为 300 GiB，入口在开始和运行中预留额外空间。绝对路径会影响编译产物的文件名和摘要，跨编译环境不保证逐位相同。

## 核对

实验.json 含所有条件的配置和动作表摘要。程序校验哈希后调用冻结版模型内的 main.py。仅通过独立运行.py 和环境入口.py 启动这套实验，避免遗漏测量条件或腕座几何。对照实验的中途存档、延时注入和拍照素材均未打包。原生判据内含 3 秒保持。另做的 60 秒观察记录在研究验证目录中，不在 run 命令内重复计算。
"""
    bundle['README.md']=guide.encode()
    bundle['校验值.sha256']=''.join(hashlib.sha256(b).hexdigest()+'  '+k+'\n'for k,b in sorted(bundle.items())).encode()
    return bundle
def package(v):
    home=root(v);home.mkdir(parents=True,exist_ok=True)
    assert not (home/(title(v)+'.zip')).exists()
    safety(D,306)
    items=files(v)
    path=home/(title(v)+'.pending')
    with zipfile.ZipFile(path,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=5)as z:
        for k,b in sorted(items.items()):
            assert not Path(k).is_absolute() and '..'not in Path(k).parts
            row=zipfile.ZipInfo(title(v)+'/'+k,(1980,1,1,0,0,0));row.external_attr=0o100644<<16
            z.writestr(row,b,compress_type=zipfile.ZIP_DEFLATED,compresslevel=5)
    with tempfile.TemporaryDirectory(dir=D/v)as directory:
        with zipfile.ZipFile(path)as pack:
            assert pack.testzip() is None and len(pack.namelist())==len(items)
            pack.extractall(directory)
        work=Path(directory)/title(v)
        log=[]
        cases=json.loads(items['实验.json'])['cases']
        standard=['C_L01','C_L03','C_L02','C_L11']
        extra=sorted(t for t in cases if t.startswith('C_H'))
        assert len(cases)==32+len(extra)
        for args in [['check'],['build']]+[['plan',key]for key in standard+extra]:
            out=sp.check_output([sys.executable,'-B','独立运行.py',*args],cwd=work,text=True,env=clean_env())
            log.append([args,out.splitlines()]);print(out.strip(),flush=True)
        assert all(sha(work/k)==hashlib.sha256(z).hexdigest()for k,z in items.items())
        assert len(buildids(work/'模型'))==6
    final=path.with_suffix('.zip');path.rename(final)
    digest=sha(final);final.with_suffix('.sha256').write_text(digest+'  '+final.name+'\n')
    write(O/v/'离线复编.json',dict(version=v,archive=final.name,sha=digest,bytes=final.stat().st_size,files=len(items),
         cold_build=True,menu_entries=len(cases),outside_L=extra,reader=sha(Path(__file__)),launcher=sha(HERE/'独立运行.py'),manifest=sha(O/v/'定版.json'),
         checks=[i[0]for i in log],actual_control=spec(v)['assembly']['finish/continuous.cpp'],additional_full_runs=0))
    print('local program',final.name,final.stat().st_size,digest)
if __name__=='__main__':assert __debug__;package(sys.argv[1])
