"""Lossless XZ framing for high-rate intermediates of accepted local audits.
Keep controller inputs, votes, snapshots and replay packets on line. Only
listed files of this study can be selected. Decode each candidate and
verify every byte before removing the redundant plain temporary copy.
"""
from pathlib import Path
import json,hashlib,os,stat,sys,subprocess as sp,shutil,lzma
here=Path(__file__).resolve().parent
def h(p):
    with p.open('rb')as g:return hashlib.file_digest(g,'sha256').hexdigest()
def read(p):return json.loads(p.read_text())
def locked(f):
    for link in Path('/proc').glob('[0-9]*/fd/*'):
        try:path=os.readlink(link)
        except OSError:continue
        if path==str(f):return True
    return False
def sources(root,name):
    # No source models, raw external datasets or designated baseline archives.
    assert root.name in ('终检版','提前整程','静置整程','定心整程','联试整程')
    assert name in ('A_L01','A_L05','A_L09')
    full=root/'整程'/name;meter=full.with_name(name+'-meter');allow={}
    for k,d in [('digits.f32',96),('digits.f32.contact',120),('digits.f32.hand',216),('digits.f32.split',96),
                ('harness.f64',0),('finish/m2_steps.f64',144),('finish/trajectory.csv.poses',248),
                ('finish/trajectory.csv.mesh',32),('finish/trajectory.csv.guard',0),
                ('finish/trajectory.csv.ticks',232),('finish/trajectory.csv.sensing',112)]:
        allow[full/k]=d
    for k,d in [('0.f64',176),('1.f64',176),('2.f64',176),('bearing.f64',72),('pressure.f64',96)]:
        allow[meter/k]=d
    return allow
def unpack_check(q,expected):
    with lzma.open(q,'rb')as raw:
        if hashlib.file_digest(raw,'sha256').hexdigest()!=expected:raise ValueError(q)
def archive(root,tag,action):
    items=sources(root,tag);store=root/'原始流存档'/tag;store.mkdir(exist_ok=True,parents=True)
    study={'终检版':'','提前整程':'提前验证','静置整程':'静置验证','定心整程':'定心验证','联试整程':'联试验证'}[root.name]
    ev=here.parents[2]/'验证/换抓'/study/'地面';record=read(ev/'整程'/(tag+'.json'))
    r=root/'整程'/tag;meter=r.with_name(tag+'-meter')
    assert record['native_ok'] and record['receipt']['trial_manifest']==h(r/'manifest.json')
    assert read(ev/'显示回读'/(tag+'.json'))['trial']==h(r/'manifest.json')
    assert read(ev/'逐帧指面'/(tag+'.json'))['steps']==record['steps']
    assert read(ev/'步末反力'/(tag+'.json'))['steps']==record['receipt']['late']
    assert read(ev/'全程止推'/(tag+'.json'))['records']==record['steps']
    assert (ev/'瞬时失载'/(tag+'.json')).exists()
    report=store/'inventory.json';v=read(report)if report.exists()else {}
    for f,d in items.items():
        key=f.relative_to(root/'整程').as_posix();q=store/(key+'.xz')
        assert f.resolve()==f and q.resolve()==q
        if action=='restore':
            if key not in v:continue
            info=v[key]
            if f.exists():assert h(f)==info['sha'];continue
            assert h(q)==info['archive']and shutil.disk_usage(root).free-info['n']>302*2**30
            t=f.with_name(f.name+'.restoring')
            with lzma.open(q,'rb')as raw,t.open('xb')as new:
                shutil.copyfileobj(raw,new,1<<20);new.flush();os.fsync(new.fileno())
            assert h(t)==info['sha']and t.stat().st_size==info['n']
            os.chmod(t,info['mode']);os.utime(t,ns=(info['atime'],info['mtime']));os.rename(t,f)
            continue
        if action=='pack'and key not in v:
            if not f.exists()or f.stat().st_blocks*512<8<<20:continue
            a=f.stat();assert a.st_nlink==1 and not locked(f)
            assert shutil.disk_usage(root).free>309*2**30
            sha=h(f)
            if f.is_relative_to(r):
                assert sha==read(r/'manifest.json')[f.relative_to(r).as_posix()]
            elif f.name[0] in '012':
                assert sha==read(meter/'summary.json')['stages'][('transfer','entry','finish')[int(f.name[0])]]['file_sha256']
            if d:assert a.st_size%d==0
            q.parent.mkdir(exist_ok=True,parents=True)
            temp=q.with_suffix('.part')
            args=['xz','--threads=2','--block-size=8MiB','--check=crc64','-c']
            if d:args.append('--delta=dist='+str(d))
            args.extend(['--lzma2=preset=1',str(f)])
            with temp.open('xb')as stream:
                sp.run(args,stdout=stream,check=True);stream.flush();os.fsync(stream.fileno())
            unpack_check(temp,sha)
            if temp.stat().st_blocks>=a.st_blocks:
                temp.unlink();continue
            temp.rename(q)
            v[key]=dict(n=a.st_size,mode=stat.S_IMODE(a.st_mode),atime=a.st_atime_ns,mtime=a.st_mtime_ns,
                        sha=sha,archive=h(q),packed=q.stat().st_size,blocks=a.st_blocks,delta=d)
            t=report.with_suffix('.part')
            with t.open('w')as g:
                json.dump(v,g,ensure_ascii=False,indent=1);g.flush();os.fsync(g.fileno())
            t.replace(report)
        if key in v:
            info=v[key];assert info['archive']==h(q)
            if action=='verify':unpack_check(q,info['sha'])
            if action=='pack'and f.exists():
                assert f.stat().st_nlink==1 and not locked(f)and f.stat().st_mtime_ns==info['mtime']and h(f)==info['sha']
                f.unlink()
                print(key,round((info['blocks']*512-info['packed'])/2**20,2),'MiB saved',flush=True)
    assert all((root/'整程'/key)in items for key in v)
    print(tag,action,len(v),h(report),shutil.disk_usage(root).free/2**30,flush=True)
if __name__=='__main__':
    assert __debug__ and sys.argv[3]in ('pack','restore','verify')
    archive(Path(sys.argv[1]).resolve(),sys.argv[2],sys.argv[3])
