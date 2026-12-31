"""Materialise only the recorded station, wrist / digit histories and
post-run meters required for unscored counterfactuals. No reference
trajectory is supplied to a controller during integration."""
import os,sys,shutil,json,hashlib,csv,tempfile
from pathlib import Path
HERE=Path(__file__).resolve().parent
AD=HERE.parents[2];W=AD.parent;Q=HERE.parent/'统一控制'
sys.path[:0]=[str(Q),str(HERE.parent/'复握'),str(HERE.parent),str(HERE.parent/'并行'),str(AD/'程序')]
from 比对实参 import sha,read,write,canonical
OUT=AD/'验证/五组闭环'
BASE=AD/'验证/同版地面/V10'
def table(f):
    with f.open() as stream:return [x for x in csv.DictReader(stream)if None not in x.values()]
def logbelow(s):return max(0.0,shutil.disk_usage(s).free/2**30-300.)
def prepare(U,tag):
    sys.path.insert(0,str(W/'管理'))
    from 统一结果封存 import unpack
    rec=read(BASE/'地面/整程'/(tag+'.json'))
    cap=U/'V10/新策略/联试整程/整程'/tag;old=cap.with_name(tag+'-meter')
    out=U/'统一闭环/来源'/tag;out.mkdir(parents=True,exist_ok=True)
    snap=read(cap/'manifest.json');assert rec['receipt']['trial_manifest']==sha(cap/'manifest.json')
    stages=read(old/'summary.json')['stages']
    index=read(U/'V10/冷存'/tag/'索引.json')
    def put(k):
        parts=k.split('/',1);part=parts[1];dst=out/part
        assert parts[0]in ('主试','监测')
        path=(cap if parts[0]=='主试'else old)/part
        expected=snap[part]if parts[0]=='主试'else stages['finish']['file_sha256']
        dst.parent.mkdir(parents=True,exist_ok=True)
        if not dst.exists():
            if path.exists():
                assert path.is_file() and sha(path)==expected;dst.symlink_to(path)
            else:
                s=index[k];assert s['sha']==expected and logbelow(U)>3+s['size']/2**30
                tmp=dst.with_suffix('.rolling')
                with tmp.open('xb')as g:unpack(s,g)
                assert sha(tmp)==expected
                tmp.rename(dst)
        assert sha(dst)==expected
        return expected
    keys=['start/live.mjb','start/arm.mjb','start/carry.npz','pickup/prefix.json','pickup/depth.npz','harness.json',
          'wire_contact.json','finish/request.json','input.json']
    keys+=['finish/trajectory.csv.'+n for n in ('policy','forces','qualification','lock','regrasp','reserve','preload','datum','gap','events','pair','shoulder')]
    keys+=sorted(k for k in snap if k.startswith('finish/trajectory.csv.at_'))
    saved={k:put('主试/'+k)for k in keys}
    write(out/'manifest.json',saved)
    evidence=dict(tag=tag,raw=sha(cap/'manifest.json'),subset=sha(out/'manifest.json'),review=sha(BASE/'地面/整程'/(tag+'.json')))
    write(OUT/'起点'/(tag+'.json'),evidence)
    print('checkpoint inputs verified',tag,len(keys),round(logbelow(U),2),flush=True)
    a=['主试/finish/trajectory.csv.sensing','主试/finish/trajectory.csv.guard','监测/2.f64','主试/finish/m2_steps.f64']
    meters={k.split('/',1)[1]:put(k) for k in a}
    write(out/'observers.json',meters)
    print('meters verified',tag,len(meters),round(logbelow(U),2),flush=True)
if __name__=='__main__':
    assert __debug__
    for k in sys.argv[2:]:prepare(Path(sys.argv[1]).resolve(),k)
