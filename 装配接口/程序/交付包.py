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
list_quick=[f'{I}/三指地面回放.html',f'{H}/J599_模型说明与验证.pdf',f'{H}/视图/J599_结构与装配.html',f'{H}/视图/J599_双向启停.html',
 f'{M}/视图/M3_结构与装配.html',f'{H}/视图/渲染/R2_profile.png',f'{M}/视图/渲染/M3_separated.png',
 f'{I}/验证/同驱动/两款同驱动.csv',f'{I}/验证/双向慢转/同轴8秒.csv']
list_quick+=[f'{I}/{x}'for x in ['双模型核验.pdf','接触与装配核验.html','验证/原件索引.csv',
 '验证/静摩擦/八例/新旧对照.csv','验证/静摩擦/八例/三指原始峰值.csv','验证/静摩擦/地面/汇总.csv']]
list_quick+=[f'{H}/模型/实测/{x}'for x in ['README.md','力矩记录.csv','角度阶次.py']]
list_quick+=[f'{g}/视图/{k}-license.txt'for g in [H,M,S]for k in ['three','fflate']]
list_quick+=[f'{S}/{x}'for x in ['视图/J599_结构与装配.html','视图/J599_三次卡顿.html','视图/渲染/S3_profile.png','验证/所有试算.csv']]
list_quick+=[f'{I}/验证/三次/双向慢转/同轴8秒.csv']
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
    s=(ad/'打开模型.html').read_text()
    s=s.replace('href="三指地面回放.html"','href="装配接口/三指地面回放.html"').replace('href="验证/','href="装配接口/验证/').replace('href="../','href="').replace('src="../','src="')
    for name in ['接触与装配核验.html','双模型核验.pdf']:
        s=s.replace(f'href="{name}"',f'href="装配接口/{name}"')
    if quick:
        s=re.sub(r'<td><a href="[^"]+\.FCStd".*?</td>','',s)
        s=s.replace('<th>模型文件</th>','').replace('STEP 和 FreeCAD 使用毫米，GLB 使用米。两端在自由状态下相隔 18 mm，便于分别检查。','此包供查阅，三维几何已嵌入。可编辑的 STEP、FreeCAD、GLB 和计算程序在完整工程包中。')
        s=s.replace('tr td:last-child{grid-row:3;grid-column:1/-1;margin-top:4px;white-space:normal}','')
    return s.encode()
def files(quick):
    if quick:return list_quick
    fl=sp.check_output(['git','ls-files','-z','--',H,S,M,I,'模型核验/数据/牙面截面.csv'],cwd=root).decode().strip('\0').split('\0')
    assert f'{I}/模型/双槽22D.npz'in fl and all(f in fl for f in list_quick)
    assert not sp.check_output(['git','diff','HEAD','--name-only','--',H,S,M,I],cwd=root).strip()
    unknown=sp.check_output(['git','ls-files','--others','--exclude-standard','-z','--',H,S,M,I],cwd=root)
    if unknown:raise ValueError('uncommitted deliverables: '+unknown.decode()[:300])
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
def pack(dest,quick):
    paths=files(quick);tag='J35-Viewer'if quick else 'J35-Models'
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
            if quick and f.endswith('双向启停.html'):
                b=b.decode().replace('../力学接口.md','../J599_模型说明与验证.pdf#page=5').encode()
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
    if name.exists()and not quick:raise FileExistsError(name)
    temp.replace(name)
    with name.open('rb')as f:code=hashlib.file_digest(f,'sha256').hexdigest()
    print(name.name,len(manifest),name.stat().st_size,code,flush=True)
    return name
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('dest',type=Path)
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--full',action='store_true')
    mode.add_argument('--step',action='store_true')
    a=p.parse_args()
    if a.step:step_only(a.dest.resolve())
    else:pack(a.dest.resolve(),not a.full)
