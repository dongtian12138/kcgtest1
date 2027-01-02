"""Store and reload only the temporary, ungraded restart observations.
Each signal is reversible. Decode, verify and sync before releasing RAM."""
from 轴系短段 import *
from 交接后段预检 import loc
from 封存 import archive
import tempfile,stat
def digest(root):
    files={}
    for p in root.rglob('*'):
        assert p.resolve()==p and p.stat().st_uid==os.getuid()
        if p.is_dir():continue
        assert stat.S_ISREG(p.stat().st_mode) and p.stat().st_nlink==1
        files[p.relative_to(root).as_posix()]=dict(bytes=p.stat().st_size,sha=sha(p))
    return files
def decode(folder,x,to=None):
    for name,r in x.items():
        path=folder/(name+'.zst')
        assert path.resolve()==path and path.is_relative_to(folder)
        assert r['packed']==sha(path)
        if to:
            goal=to/name
            assert goal.resolve()==goal and goal.is_relative_to(to)
            goal.parent.mkdir(parents=True,exist_ok=True)
        with sp.Popen(['zstd','-qdc',path],stdout=sp.PIPE)as proc,proc.stdout as src:
            if to:
                with goal.open('xb')as g:d=archive.coded(src,g,r['channel'],True)
            else:d=archive.coded(src,None,r['channel'],True)
            assert d==(r['sha'],r['bytes']) and proc.wait()==0
        if to:assert sha(goal)==r['sha']

def store(top,report,action):
    ref=read(top/'登记.json');rec=read(report)
    assert ref['v']==rec['v']and not ref['scored'] and not ref['from_tray']and not rec['scored']
    assert rec.get('launch',rec.get('prototype'))==sha(top/'登记.json')
    dest=top/'采样';marker=top/'已存.json'
    if action=='pack':
        root=buffer(top)
        assert read(root/'run.json')['warnings']==[]
        allfiles=digest(root)
        count=sum(f['bytes']for f in allfiles.values())
        if not marker.exists():
            assert not dest.exists()and shutil.disk_usage(D).free-count>304*2**30
            rows={};staging=Path(tempfile.mkdtemp(prefix='archiving-',dir=top))
            for name,r in allfiles.items():
                p=root/name;target=staging/(name+'.zst')
                target.parent.mkdir(parents=True,exist_ok=True)
                typ=p.name if p.name in archive.widths else ''
                with target.open('xb')as f,sp.Popen(['zstd','-q','-T1','-8','-c'],stdin=sp.PIPE,stdout=f)as z,p.open('rb')as original:
                    with z.stdin:check=archive.coded(original,z.stdin,typ,False)
                    assert z.wait()==0 and check==(r['sha'],r['bytes'])
                    f.flush();os.fsync(f.fileno())
                rows[name]=dict(**r,channel=typ,packed=sha(target))
            decode(staging,rows)
            staging.rename(dest)
            write(marker,dict(reader=sha(Path(__file__)),source=sha(report),compressed=True,raw=count,files=rows))
        else:
            rows=read(marker)['files']
            decode(dest,rows)
        assert marker.exists()and sha(report)==read(marker)['source'] and digest(root)==allfiles
        assert allfiles=={k:dict(sha=a['sha'],bytes=a['bytes'])for k,a in rows.items()}
        assert all(archive.closed(root/name) for name in allfiles)and root==buffer(top)
        shutil.rmtree(root)
        print(top.name,len(rows),'verified','MiB',round(count/2**20,1),'to',round(sum(p.stat().st_size for p in dest.rglob('*')if p.is_file())/2**20,1))
        return
    row=read(marker);assert row['source']==sha(report)
    if action=='verify':decode(dest,row['files']);print('verified',top.name,len(row['files']));return
    assert action=='restore'
    ram=Path('/dev/shm')
    assert not Path(read(top/'暂存.json')['dir']).exists()
    assert shutil.disk_usage(ram).free-row['raw']>4*2**30
    assert 1024*int(next(x for x in Path('/proc/meminfo').read_text().splitlines()if x.startswith('MemAvailable:')).split()[1])-row['raw']>10*2**30
    root=Path(tempfile.mkdtemp(prefix='axis-j599-',dir=ram))
    decode(dest,row['files'],root)
    write(top/'暂存.json',dict(dir=str(root)))
    assert buffer(top)==root
    print('restored',top.name,len(row['files']))
if __name__=='__main__':
    assert __debug__
    op,trial,a,b=sys.argv[1:]
    u=work('P77',trial,a,int(b))if a in ('axes','direct')else loc(trial,int(a),int(b))
    store(*u,op)
