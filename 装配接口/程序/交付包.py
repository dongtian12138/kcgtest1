"""Build a deterministic local archive from the released research files.
The quick viewer contains no material supplied privately or remote dependencies.
The complete package is taken from a committed tree; neither includes run-state caches.
"""
import sys,os,argparse,subprocess as sp,hashlib,zipfile,tempfile,io,re
from pathlib import Path
from html.parser import HTMLParser
from urllib.parse import unquote,urlsplit
from pathlib import PurePosixPath
import posixpath
ad=Path(__file__).resolve().parents[1];root=ad.parent
H='J599-R2';S='J599-S3';M='TE-D38999-J35-M3';I='装配接口'
sys.path.insert(0,str(ad/'程序/辨识/交付'))
from 入口 import portal
list_quick=[f'{I}/{x}'for x in [
    '双模型核验.pdf','接触与装配核验.html','双环境核验.html','止推修正核验.html','止推对照.html','双向转动.html','验证/原件索引.csv','验证/实物/投影直径.csv',
    '验证/L定版/逐指峰值部位.csv','验证/L定版/逐例整程.csv','验证/L定版/逐例指力.csv','验证/L定版/逐例接触和线束.csv',
    '验证/L整程/逐例整程.csv','验证/L整程/逐例指力.csv','验证/L整程/逐例接触和线束.csv',
    '验证/L整程/逐指峰值部位.csv','验证/L整程/逐次起牙相位.csv','验证/L整程/同轴密封参考.csv']]
list_quick+=[f'{g}/视图/{k}-license.txt'for g in [M,S]for k in ['three','fflate']]
list_quick+=[f'{S}/{x}'for x in ['视图/J599_结构与装配.html','视图/J599_三次卡顿.html','视图/渲染/S3_profile.png','验证/所有试算.csv']]
list_quick+=[f'{M}/视图/M3_结构与装配.html',f'{M}/视图/渲染/M3_separated.png']
def publishable(k):
    if not k.startswith(I+'/'):return True
    rel=k.split('/',1)[1]
    if rel in ('八例结果.md','地面校核.md','首轮地面.md','步长与力峰.md','中止复核.md','齿谷验证.md','三维转动.md','复跑.md'):return False
    if rel in ('复验.py','三指地面回放.html','复验/基线4输入.zip','复验/输入来源.json','程序/地面.py',
               '程序/八例汇总.py','程序/入口检查.cjs','程序/棱边复验.py','程序/步长对照.py'):return False
    if rel.startswith(('程序/核验/','程序/回放/','程序/对照/')):return False
    if not rel.startswith('验证/'):return True
    f=rel.split('/',1)[1]
    # Quarantined tray data and any graphics derived from those earlier
    # observer runs must not be mixed with current operating conditions.
    if f in ('原件索引.csv','入口.json','双槽表.json','TE指面.json','J599指面.json'):return True
    groups=('实物/','平衡/','导向/','尾牙/','双向慢转/','L整程/','L定版/','L修正/','辨识/实物几何/TE_L05.json','三维旋转/分离证据.json','慢速载荷/','三次/双向慢转/','三次/慢速载荷/',
            '跨界/传力/','跨界/牙端/','跨界/导程回读/','跨界/边界旋转/','压力/最小分离/','压力/壳体/',
            '压力/导向实体/','压力/起牙/','滑动/传力/')
    return f.startswith(groups)
def sha(s):return hashlib.sha256(s).hexdigest()
class Verify(HTMLParser):
    def __init__(self,name,members):
        super().__init__();self.members=members;self.name=name
    def handle_starttag(self,tag,attrs):
        for k,source in attrs:
            if k not in ('href','src')or not source or source.startswith(('#','data:','https://')):continue
            f=unquote(urlsplit(source).path)
            full=posixpath.normpath(posixpath.join(posixpath.dirname(self.name),f))
            assert full in self.members,(self.name,full)
def index(quick):
    return portal('quick' if quick else 'full',True).encode()
def files(quick):
    if quick:return list_quick
    fl=sp.check_output(['git','ls-files','-z','--',H,S,M,I,'模型核验/数据/牙面截面.csv'],cwd=root).decode().strip('\0').split('\0')
    fl=[k for k in fl if publishable(k)]
    assert f'{I}/模型/双槽22D.npz'in fl and all(f in fl for f in list_quick)
    dirty=set(sp.check_output(['git','diff','HEAD','--name-only','-z','--',H,S,M,I],cwd=root).decode().split(chr(0)))
    changed=dirty.intersection(fl)
    if changed:raise ValueError(('uncommitted release paths',sorted(changed)[:6]))
    for k in ('装配接口/程序/辨识/交付/入口.py','装配接口/装配回放.py','装配接口/验证/L整程/出线核对.json','装配接口/验证/L定版/出线核对.json','装配接口/验证/L定版/腕部贴合.json','装配接口/模型/显示网格/来源.json'):
        assert k in fl,k
    return fl
def step_only(dest):
    parts={
        'J599_A_empty.step':root/S/'模型/CAD/J599_pair.step',
        'J599_B_sockets.step':root/S/'模型/CAD/J599_pair_socket_metal.step',
        'J599_C_128_pairs.step':root/S/'模型/CAD/J599_pair_full.step',
        'TE_M31_128_pairs.step':root/M/'模型/CAD/M3_pair.step'}
    note="""25-35 N    /    J599 S3.0    /    TE D38999 M3.1

J599_A_empty.step       无针插头 + 空孔插座                         441 个实体
J599_B_sockets.step     无针插头 + 128 组金属插孔                  953 个实体
J599_C_128_pairs.step   128 根插针 + 128 组金属插孔             1,081 个实体
TE_M31_128_pairs.step   装配程序所用 TE 外形，128 对装齐       1,082 个实体

一个文件是一套独立总装。任选一套打开，不用叠加导入。
四套都采用毫米。插座口为基准，插头前端与其相距 18 mm，便于检查自由形状。
CAD 不含线缆和尾罩。颜色、动画检视、接触力表和机器人接口另见完整工程包。

手持样件只有插头未装针已经确认，插座内的金属插孔不能由照片判定。
J599 按样件反馈约旋松一圈出现三次卡顿，内置每圈三个阻力区的等效端面。实物齿数未知。
TE 采用另一种双排齿和双片弹簧的候选结构。两款预压与摩擦均未做实物标定。
这些文件仅供装配研究，不能直接用作加工图或实机操作限值。
"""
    dest.mkdir(exist_ok=True,parents=True);tmp=dest/'J35-STEP.part';name=dest/'J35-STEP.zip'
    digest={}
    with zipfile.ZipFile(tmp,'w')as archive:
        def write(k,b):
            member=zipfile.ZipInfo('J35-STEP/'+k,(2026,12,30,0,0,0));member.external_attr=0o100644<<16
            archive.writestr(member,b,compress_type=zipfile.ZIP_DEFLATED,compresslevel=6)
            digest[k]=sha(b)
        for filename,f in parts.items():
            b=f.read_bytes()
            assert b.startswith(b'ISO-10303-21;')and b.rstrip().endswith(b'END-ISO-10303-21;')
            assert not os.fsencode(str(Path.home())+'/')in b
            write(filename,b)
        write('README.txt',note.encode('utf-8-sig'))
        write('SHA256SUMS.txt',''.join(f'{v}  {k}\n'for k,v in digest.items()).encode())
    with zipfile.ZipFile(tmp)as archive:
        assert len(archive.namelist())==len(digest)
        for k,h in digest.items():assert sha(archive.read('J35-STEP/'+k))==h
        for k,f in parts.items():assert sha(f.read_bytes())==digest[k]
    tmp.replace(name);print(name.name,len(digest),name.stat().st_size,sha(name.read_bytes()),flush=True)
    return name
def pack(dest,quick,preview=False):
    status=__import__('json').loads((ad/'验证/L定版/统计.json').read_text())
    if not preview:
        if not status['corrected_bearing']or status['totals']['C']['completed']!=32 or status['totals']['TE']['completed']!=32:
            raise ValueError('complete the two L matrices before release')
        sp.run([sys.executable,'-B',ad/'程序/交付自检.py','--strict'],check=True)
    paths=files(quick);tag='J35-Viewer'if quick else 'J35-Models'
    if preview:tag+='-Preview'
    name=dest/(tag+'.zip')
    dest.mkdir(exist_ok=True,parents=True);temp=dest/(tag+'.part')
    manifest=[]
    with zipfile.ZipFile(temp,'w',allowZip64=True)as z:
        def write(k,u):
            assert not set(PurePosixPath(k).parts)&{'..','构建','私有比对','管理','临时','样件原图'}
            assert not k.lower().endswith(('.jpg','.jpeg','.log','.bak','.tmp','.pyc','.f64','.so','.mjb'))
            assert os.fsencode(str(Path.home())+'/')not in u and not re.search(rb'(?:PN|SN) +[0-9]{8}\b',u),k
            n=zipfile.ZipInfo('J35/'+k,(2026,12,30,0,0,0));n.external_attr=0o100644<<16
            mode=zipfile.ZIP_STORED if k.lower().endswith(('.fcstd','.glb.gz','.png','.pdf','.npz','.blend'))else zipfile.ZIP_DEFLATED
            z.writestr(n,u,compress_type=mode,compresslevel=5)
            manifest.append((sha(u),k))
        write('打开模型.html',index(quick))
        if not quick:
            rev=sp.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip()
            write('SOURCE.txt',('https://github.com/dongtian12138/kcgtest1/tree/'+rev+'\n').encode())
        for f in sorted(paths):
            x=root/f
            assert x.is_file() and not x.is_symlink()
            b=x.read_bytes()
            if quick and f in (I+'/接触与装配核验.html',I+'/双向转动.html'):
                b=b.decode().replace('href="打开模型.html"','href="../打开模型.html"').encode()
            write(f,b)
        write('SHA256SUMS.txt',''.join(f'{d}  {p}\n'for d,p in manifest).encode())
    with zipfile.ZipFile(temp)as z:
        assert len(z.infolist())==len(manifest)==len(set(z.namelist()))
        for d,f in manifest:
            key='J35/'+f;b=z.read(key)
            assert sha(b)==d
            if f.endswith('.html') and '/程序/' not in f:  # unexpanded templates live under 程序
                v=Verify(key,z.namelist())
                v.feed(b.decode());v.close()
        if not quick:
            members=set(z.namelist())
            for entry in members:
                if not entry.endswith('.md'):continue
                data=z.read(entry).decode('utf8')
                for url in re.findall(r'\]\(([^)]+)\)',data):
                    if url.startswith(('#','http:','https:','data:')):continue
                    rel=unquote(url.split('#',1)[0])
                    full=posixpath.normpath(posixpath.join(posixpath.dirname(entry),rel))
                    assert full in members or any(x.startswith(full+'/')for x in members),(entry,url)
            for variant in ('mirror','symmetric','shift','flat'):
                assert f'J35/{I}/验证/平衡/面形对照/{variant}/A_free_7680.json'in members
            assert not any('/复验/基线4输入' in x or '/交付件/' in x or 'KCG_HandKit' in x for x in members)
    if name.exists()and not quick:raise FileExistsError(name)
    temp.replace(name)
    with name.open('rb')as f:code=hashlib.file_digest(f,'sha256').hexdigest()
    print(name.name,len(manifest),name.stat().st_size,code,flush=True)
    return name
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('dest',type=Path)
    p.add_argument('--preview',action='store_true')
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--full',action='store_true')
    mode.add_argument('--step',action='store_true')
    a=p.parse_args()
    if a.step:step_only(a.dest.resolve())
    else:pack(a.dest.resolve(),not a.full,a.preview)
