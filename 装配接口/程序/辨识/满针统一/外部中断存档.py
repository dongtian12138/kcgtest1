"""Keep a distinct, ungraded record of interrupted launches. Scored
restarts never load partial state. Lossless packing only for closed,
privately owned diagnostic streams. Record every pre-compression byte."""
from 进度 import *
from 封存 import archive
from 展开核查 import checkrun
from pathlib import Path
import math,stat
GEN='P76'
TAGS=('C_H01','C_H03','C_L10')
def locate(t):
    assert t in TAGS
    x=Path(GEN)/'外部中断'/t
    return D/x,O/x
def relocate(t):
    home,out=locate(t)
    p,g,o=paths(GEN,t)
    logs=[p.with_suffix('.log'),p.with_suffix('.ndjson'),D/GEN/(t+'-运行.log')]
    assert not home.exists()and not out.exists()
    assert not (p/'result.json').exists()and not (p/'manifest.json').exists()
    assert not (g/'summary.json').exists()and not (o/'整程.json').exists()
    assert all(archive.closed(k) for k in logs+[g/'2.f64',p/'finish/trajectory.csv.poses'])
    assert all(q.is_file()for q in logs)
    with logs[1].open() as f:last=json.loads(f.read().splitlines()[-1])
    assert last[0].startswith('2027-01-02T05:49:') and last[1]>300.
    record=checkrun(GEN,t)
    files=[k for w in (p,g) for k in w.rglob('*')if k.is_file()]
    assert all(not k.is_symlink()and k.stat().st_uid==os.getuid()for k in files)
    assert all(k.is_file()for k in [p/'finish/trajectory.csv.events',p/'finish/trajectory.csv.forces'])
    actions=lines(p/'finish/trajectory.csv.forces')
    events=lines(p/'finish/trajectory.csv.events')
    data=dict(v=GEN,t=t,from_tray=True,scored=False,completed=False,reason='session_interrupted',
       registration=sha(o/'登记.json'),original_time=read(o/'登记.json')['started'],last_log_utc=last[0],
       last_available_gib=last[1],loaded=record,notes='Interrupted before native assessment. Do not splice, reuse a terminal state, or count as an assembly result.',
       writer=sha(Path(__file__)),last_action=actions[-1],events=events,
       active_protection=sum(int(z['event'])>0 for z in events))
    assert set(k.name for k in o.iterdir())=={'登记.json','设定.toml'}
    home.mkdir(parents=True);out.parent.mkdir(parents=True,exist_ok=True)
    p.rename(home/'主试');g.rename(home/'监测');o.rename(out)
    for f in logs:f.rename(home/f.name)
    assert sha(out/'登记.json')==data['registration']
    write(out/'现场.json',data)
    print(t,'interrupted at',data['last_action']['index'],data['active_protection'],'positive guards',flush=True)

def pack(t):
    home,out=locate(t);proof=read(out/'现场.json');index=home/'压缩清单.json'
    assert not proof['completed']and not proof['scored']and proof['registration']==sha(out/'登记.json')
    assert not (home/'主试/result.json').exists()
    records=read(index)if index.exists()else {}
    for d in ['主试','监测']:
        for k in sorted((home/d).rglob('*')):
            if not k.is_file()or k.name not in archive.widths:continue
            if k.name=='poses.npy':continue
            a=k.stat()
            if a.st_size<2**20 or a.st_nlink!=1:continue
            assert k.resolve()==k and k.is_relative_to(home)and archive.closed(k)and a.st_uid==os.getuid()
            assert shutil.disk_usage(k).free-a.st_size>303*2**30
            name=k.relative_to(home).as_posix()
            digest=archive.sha(k)
            if name in records:row=records[name]
            else:
                store=home/(name.replace('/','_')+'.zst')
                assert not store.exists()
                with store.open('xb')as dest,sp.Popen(['zstd','-q','-T1','-7','-c'],stdin=sp.PIPE,stdout=dest)as z,k.open('rb')as rawfile:
                    with z.stdin:ans=archive.coded(rawfile,z.stdin,k.name,False)
                    assert z.wait()==0 and ans==(digest,a.st_size)
                    dest.flush();os.fsync(dest.fileno())
                row=dict(method='diff-zstd',transform=k.name,sha=digest,size=a.st_size,packed=archive.sha(store),
                    store=store.relative_to(archive.d).as_posix(),mtime=a.st_mtime_ns,mode=stat.S_IMODE(a.st_mode))
            archive.unpack(row)
            assert row['sha']==archive.sha(k)==digest and k.stat().st_ino==a.st_ino and archive.closed(k)
            records[name]=row;archive.save(index,records)
            assert read(index)[name]==row
            k.unlink()
    write(out/'信号摘要.json',dict(registration=proof['registration'],index=sha(index),
        streams={key:dict(sha=x['sha'],size=x['size'])for key,x in records.items()}))
    print(t,'verified pack',len(records),'available',round(shutil.disk_usage(D).free/2**30,2),flush=True)
def verify(t):
    home,out=locate(t)
    doc=read(out/'信号摘要.json')
    assert doc['index']==sha(home/'压缩清单.json')
    for k,row in read(home/'压缩清单.json').items():
        assert row['sha']==doc['streams'][k]['sha']
        archive.unpack(row)
    print(t,'verified',len(doc['streams']))
def restore(t):
    home,out=locate(t)
    doc=read(out/'信号摘要.json')
    assert doc['index']==sha(home/'压缩清单.json')
    for k,row in read(home/'压缩清单.json').items():
        f=home/k
        assert f.resolve()==f and f.is_relative_to(home)
        if not f.exists():
            assert shutil.disk_usage(home).free-row['size']>305*2**30
            tmp=f.with_name(f.name+'.partial')
            with tmp.open('xb')as dest:archive.unpack(row,dest)
            assert sha(tmp)==row['sha']
            os.chmod(tmp,row['mode']);os.utime(tmp,ns=(row['mtime'],row['mtime']));tmp.rename(f)
        assert sha(f)==row['sha']
if __name__=='__main__':
    assert __debug__
    for t in sys.argv[2:]:
        dict(relocate=relocate,pack=pack,verify=verify,restore=restore)[sys.argv[1]](t)
