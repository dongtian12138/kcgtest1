"""Consolidate duplicate simulation CSVs made by the local viewer build.
The primary archive, manifests, visualization and user assets remain
intact. Use restore V to recreate the transient exporter's copy."""
from 封存 import *
def run(op,v,t):
    assert op in ('pack','restore','verify')
    p,g,o=trial(v,t)
    home=D/v/'回放记录'/t
    a=home/'finish/trajectory.csv';idx=home/'校验清单.json'
    note=D/v/'存储'/t/'回放副本.json'
    if not idx.exists():return 0
    assert sha(idx)==read(o/'回放提取.json')['files']
    key='finish/trajectory.csv';archive_index=D/v/'存储'/t/'清单.json'
    if not archive_index.is_file()or'主试/'+key not in read(archive_index):return 0
    row=read(archive_index)['主试/'+key]
    expected=read(idx)[key]
    assert expected==row['sha']==read(p/'manifest.json')[key]
    assert a.is_relative_to(D/v/'回放记录') and a.resolve()==a
    ready=read(note)if note.exists()else None
    if ready:assert ready['sha']==expected
    if op=='pack' and not a.exists() and ready:return 0
    if op=='restore' and ready and not a.exists():
        assert shutil.disk_usage(D).free-row['size']>305*2**30
        temp=a.with_name('trajectory.csv.restoring')
        with temp.open('xb')as f:decode(archive,row,f);f.flush();os.fsync(f.fileno())
        assert sha(temp)==expected
        os.chmod(temp,ready['mode']);os.utime(temp,ns=(ready['atime'],ready['mtime']));temp.replace(a)
    if a.exists():
        b=a.stat();assert sha(a)==expected and b.st_size==row['size']
        if op=='pack' and b.st_nlink==1 and b.st_uid==os.getuid() and not os.listxattr(a) and archive.closed(a):
            decode(archive,row)
            meta=dict(path=key,sha=expected,mode=stat.S_IMODE(b.st_mode),atime=b.st_atime_ns,mtime=b.st_mtime_ns,manifest=sha(idx))
            assert a.stat().st_ino==b.st_ino and a.stat().st_mtime_ns==b.st_mtime_ns and sha(a)==expected
            archive.save(note,meta);assert read(note)==meta and archive.closed(a)
            a.unlink()
            return b.st_blocks*512
    else:
        assert ready and ready['manifest']==sha(idx)
        decode(archive,row)
    return 0
if __name__=='__main__':
    assert __debug__ and len(sys.argv)>=3
    mode=sys.argv[1];total=0
    for v in sys.argv[2:]:
        assert v.startswith('P')and v[1:].isdigit()
        for folder in (D/v/'回放记录').glob('C_L??'):
            if (D/v/'存储'/folder.name/'清单.json').is_file():total+=run(mode,v,folder.name)
    print(mode,round(total/2**20,2),'MiB',round(shutil.disk_usage(D).free/2**30,3))
