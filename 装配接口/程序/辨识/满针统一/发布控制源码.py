"""Make tested control sources directly browsable and retain byte-exact
archives matching the frozen ledger. No CAD, contact assets, vendor SDK,
images, accounts, runtime binaries or private machine paths are exported."""
from 公用 import *
from 可取证 import check
import zipfile,io,re
headers='center contact fields grasp grip_bridge load_guard monitor rim seek slide traction transfer_load tuning wrench'.split()
logic='acquisition backoff check corridor crossing departure feed_model ledger observer retention station transfer transmission'.split()
optics='schedule 光学接口 视觉止口 外环角观测 后环测高'.split()
handover='datum estimate inhand registration route sequence'.split()
def names():
    return ['finish/continuous.cpp','profiles.py']+[
      'control/'+h+'.hpp'for h in headers]+['finish/'+h+'.hpp'for h in logic]+[
      'finish/'+h+'.py' for h in optics]+['twin/'+h+'.py'for h in handover]
def package_sources(v):
    m=cmodel(v);w=O/v;conf=spec(v);doc=read(w/'同版整程.json')
    assert doc['identity']==conf['root']and conf['model']=='S5-C'
    completed=[row for row in doc['cases']if row['complete']]
    if (w/'独立供件预登记.json').exists():
        from 独立供件验证 import summarize
        additional,pending=summarize(v)
        completed+= [row for row in additional.values()if row['complete']]

    assert completed
    for row in completed:
        z=check(v,row['t'])
        assert z['approved']and z['execution']==conf['root']
    raw={}
    files=names()
    if (conf.get('promoted')or {}).get('frame'):
        files+=['finish/cable_view.py']
    for key in files:
        a=m/key;assert a.resolve()==a and a.is_relative_to(m) and not a.is_symlink()
        assert sha(a)==conf['assembly'][key]
        raw[key]=a.read_bytes()
    raw['控制.toml']=(D/v/'控制.toml').read_bytes()
    assert all(k not in raw['控制.toml']for k in (b'C_H',b'C_L'))
    source=w/'控制源码';source.mkdir(exist_ok=True)
    memory=io.BytesIO();inventory={}
    def save(f,a):
        if f.exists():assert f.read_bytes()==a,f
        else:f.parent.mkdir(parents=True,exist_ok=True);f.write_bytes(a)
    with zipfile.ZipFile(memory,'w')as archive:
        for key,x in sorted(raw.items()):
            forbid=rb'/home/|/tmp/|gh[pousr]_[A-Za-z0-9_]{15,}|github_[a-z]{3}_[a-zA-Z0-9_]{20,}|PRIVATE KEY'
            assert not re.search(forbid,x),key
            y=('\n'.join(s.rstrip(' \t')for s in x.decode('utf8').splitlines()).rstrip('\n')+'\n').encode()
            f=source/key;save(f,y)
            archive.writestr(zipfile.ZipInfo(key,(1980,1,1,0,0,0)),x,compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
            inventory[key]=dict(raw=hashlib.sha256(x).hexdigest(),view=sha(f),identical=x==y)
    target=source/'控制原文.zip';save(target,memory.getvalue())
    with zipfile.ZipFile(target)as z:
        assert set(z.namelist())==set(raw)and not z.testzip()
        for k,x in raw.items():
            assert z.read(k)==x and hashlib.sha256(x).hexdigest()==inventory[k]['raw']
    meta=dict(v=v,release=sha(w/'定版.json'),root=conf['root'],files=inventory,raw_zip=sha(target),
         raw_bytes=target.stat().st_size,source=sha(Path(__file__)),standalone_simulator=False)
    write(source/'源码校验.json',meta)
    note=f"""# {v} 实跑控制源码

[整程结果](../双环境记录.md) · [算法说明](../统一控制说明.md) · [冻结清单](../定版.json) · [原文件包](控制原文.zip)

| 要查的内容 | 文件 |
|---|---|
| 初始抓持与接触寻键 | [抓取](control/grasp.hpp) · [寻键](control/seek.hpp) |
| 触测、抓位与三指压力 | [高度](control/rim.hpp) · [受力估计](control/wrench.hpp) · [握压和保护](control/load_guard.hpp) |
| 柔顺推进、换握、旋紧与卸载 | [连续控制入口](finish/continuous.cpp) · [动作表](finish/schedule.py) |
| 测功与释放 | [测功](finish/transmission.hpp) · [撤手](finish/departure.hpp) · [保持](finish/retention.hpp) |
| 外环可见部分与双视角观察 | [外环观测](finish/外环角观测.py) · [视觉接口](finish/光学接口.py) |
| 控制参数 | [名义配置](控制.toml) · [逐次实跑配置](../记录/) |

这里收录 {len(raw)} 份控制源和配置。在线文本去除了行尾空白。[原文件包](控制原文.zip)保留原始字节，已逐文件解包回读。除名义配置外各文件都与[冻结清单](../定版.json)的 `assembly` 对应。[源码校验](源码校验.json)列出原始文件和在线文本两种 SHA-256。实际外部任务边界与测量条件以各试验登记为准。

本目录用于审查控制实现，独立运行还需要对应版本的仿真模型、实际硬件几何、接触数据和运行环境。配套离线程序与回放单独保留在本机。仿真验证不构成实机许可。
"""
    if (w/'统一实跑表.md').exists():
        note=note.replace('[整程结果](../双环境记录.md)','[整程与补充试验](../统一实跑表.md)')
    if 'finish/cable_view.py'in files:
        note=note.replace('| 控制参数 |', '| 寻键后换轴和线束方向 | [手腕观测与交接坐标变换](finish/cable_view.py) |\n| 控制参数 |')
    (source/'README.md').write_text(note)
    print(v,len(raw),len(memory.getvalue()),[k for k,h in inventory.items()if not h['identical']])
if __name__=='__main__':
    assert __debug__
    for v in sys.argv[1:]:package_sources(v)
