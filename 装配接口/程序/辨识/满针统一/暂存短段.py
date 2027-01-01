"""Small, explicitly selected, unscored probe scratch only. Never send
a primary or irreplaceable motion to volatile memory. Copy each closed
artifact back by digest once the durable store has capacity."""
from 进度 import *
import tempfile,stat
def scratch(work):
    region=Path('/dev/shm')
    assert region.resolve()==region and shutil.disk_usage(region).free>6*2**30
    assert int(next(line for line in Path('/proc/meminfo').read_text().splitlines()if line.startswith('MemAvailable:')).split()[1])>14*2**20
    tmp=Path(tempfile.mkdtemp(dir=region,prefix='closed-grips-'))
    assert stat.S_IMODE(tmp.stat().st_mode)==0o700
    write(work/'暂存.json',dict(directory=str(tmp),started=now(),scored=False,script=sha(Path(__file__))))
    return tmp/'记录'
def store(v,tag):
    work=D/v/'接续试段'/tag
    assert work.resolve()==work and work.is_relative_to(D/v/'接续试段')and len(Path(tag).parts)==2
    reg=read(work/'登记.json');spec=read(work/'暂存.json')
    assert not spec['scored'] and not reg['scored']
    root=Path(spec['directory']);assert root.resolve()==root and root.parent==Path('/dev/shm') and root.name.startswith('closed-grips-')
    assert root.stat().st_uid==os.getuid() and stat.S_IMODE(root.stat().st_mode)==0o700
    r=root/'记录';target=work/'记录';assert not target.exists()
    files=[f for f in r.rglob('*')if f.is_file()]
    assert all(f.resolve()==f and f.stat().st_uid==os.getuid() and f.stat().st_nlink==1 for f in files)
    assert list(root.iterdir())==[r] and (r/'run.json').is_file() and not read(r/'run.json')['warnings']
    total=sum(f.stat().st_size for f in files)
    assert shutil.disk_usage(D).free-total>305*2**30
    receipt=read(work/'待封存.json')
    assert receipt['registration']==sha(work/'登记.json') and not receipt['scored']
    assert all(sha(r/k)==stamp['sha']for k,stamp in receipt['streams'].items())
    checksums={x.relative_to(r).as_posix():sha(x)for x in files}
    temp=work/'传输中'
    if temp.exists():assert temp.resolve()==temp and temp.is_dir()
    shutil.copytree(r,temp,dirs_exist_ok=True)
    assert checksums=={x.relative_to(temp).as_posix():sha(x)for x in temp.rglob('*')if x.is_file()}
    assert all(sha(r/k)==h for k,h in checksums.items())
    temp.rename(target)
    note=(O/v/'接续试段'/tag).with_suffix('.json')
    assert not note.exists()
    write(note,receipt);assert read(note)==receipt
    write(work/'暂存核对.json',dict(bytes=total,paths=checksums,area=sha(work/'暂存.json'),summary=sha(note)))
    shutil.rmtree(root)
    print(v,tag,total,len(checksums),receipt['retained'])
if __name__=='__main__':
    if sys.argv[1]=='store':store(*sys.argv[2:])
    else:
        from 接续试段 import run
        assert sys.argv[1]=='slice'
        v,t,mode=sys.argv[2:5]
        run(v,t,'slice',mode,*map(int,sys.argv[5:]),buffer=True)
