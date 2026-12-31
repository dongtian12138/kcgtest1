"""J599 C. Immutable model imports and isolated work/output directories."""
import os,sys,subprocess as sp,shutil,hashlib,json,datetime,math,tomllib,csv,difflib
from pathlib import Path
HERE=Path(__file__).resolve().parent
AD=HERE.parents[2];W=AD.parent;WS=W.parent
Q=HERE.parent/'统一控制';A=HERE.parent/'统一闭环'
sys.path[:0]=[str(A),str(Q),str(HERE.parent/'复握'),str(HERE.parent/'并行'),str(HERE.parent),str(AD/'程序')]
from 比对实参 import sha,canonical,read,write
from 同参入口 import common
from 顺序入口 import clean_env
L=WS/'L双环境_三指载荷估计与主动卸力'
S4=WS/'电连接器模型/苏州闽航 J599 第4版'
Z=W/'临时/机器人/定版'
G=Z/'新策略/同版地面/G14'
G14=G/'新策略/联试整程/A/模型'
V=AD/'验证/同版地面/G14'
D=Z/'新策略/满针统一'
O=AD/'验证/满针统一'
B=S4/'装配/C'
K=Z/'构建/C/模型'
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def check(x):assert __debug__ and x
def names(x):
    return {q.relative_to(x).as_posix():sha(q)for q in sorted(x.rglob('*'))if q.is_file()and not q.is_relative_to(x/'bin') and '__pycache__'not in str(q)and q.suffix not in ('.pyc','.log')}
def buildids(m):
    return {q.name:sha(q)for q in sorted((m/'bin').glob('*'))if q.is_file()and q.suffix in ('.so','.bvh')}
def safety(p,limit=311):
    assert shutil.disk_usage(p).free>limit*2**30
    assert int(next(t for t in Path('/proc/meminfo').read_text().splitlines() if t.startswith('MemAvailable:')).split()[1])>7*1024**2
def cmodel(v):return D/v/'C/模型'
def paths(v,t):
    a=D/v/'整程'/t;return a,a.with_name(t+'-meter'),O/v/'记录'/t
def ref(v='P02'):
    file=benchmark(v);z=read(file)
    assert z['tag']=='C' and z['hz'if fifth(v)else'nominal_hz']==7680
    return math.ceil(z['preseat_peak_Nm']*1000.)/1000.
def spec(v):
    doc=read(O/v/'定版.json');m=cmodel(v);card=read(m.parent/'build.json')
    assert doc['version']==v and doc['compiled']==buildids(m)
    assert doc['build']==sha(m.parent/'build.json')and card['source']==names(m)
    assert doc['baseline']==card['baseline']==sha(published(v)/'model_provenance.json')
    assert doc['settings']==sha(D/v/'控制.toml')
    assert doc['model']==model_tag(v) and doc['root']==canonical(card['source'])
    return doc

S5=S4.with_name('苏州闽航 J599 第5版')
def fifth(v):return v.startswith('P')and v[1:].isdigit()and int(v[1:])>=50
def package(v):return S5 if fifth(v)else S4
def published(v):return package(v)/'装配/C'
def model_tag(v):return 'S5-C'if fifth(v)else'S4-C'
def benchmark(v):return S5/'验证/三维/C_7680.json'if fifth(v)else S4/'验证/汇总/C_检查.json'
def half(v):return .525 if fifth(v)else .5
