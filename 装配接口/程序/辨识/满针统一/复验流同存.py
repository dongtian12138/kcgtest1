"""Lossless packing of *independent, closed, verified* trajectories.
Match complete raw and compressed checksums. Use the same two direct
compressed prefix files as an earlier archive, never link a new
experiment to a controller output, manifest, or scoring directory.
A distinct local suffix is retained in each trial's cold directory."""
from 存档复用 import cold,merge,decode
from 封存 import archive,trial
from 公用 import *
import fcntl,stat

def repeat(v,t,prior):
    assert int(v[1:])>int(prior[1:])
    if not (D/prior/'存储'/t/'清单.json').exists():return
    # Validate all three boundaries *before* trying to reduce the data.
    for x in (v,prior):
        trial(x,t)
        reg=read(O/x/'记录'/t/'登记.json')
        assert reg['from_tray']and reg['program']==spec(x)['root']
    a,b=(read(O/x/'记录'/t/'登记.json')for x in (v,prior))
    assert all(a[k]==b[k]for k in ['nominal','case','scene','task','motion','quality','harness','rig','assessment','recipe','contact'])
    source=read(D/prior/'存储'/t/'清单.json')
    home=D/v/'存储'/t;index=home/'清单.json';total=0;count=0
    keep={q['lead'] for f in D.glob('P*/存储/C_[LH]??/清单.json')for q in read(f).values()if q.get('method')=='pin-zstd'}
    with (home/'操作锁').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        record=read(index)
        for name,new in record.items():
            old=source.get(name)
            if new['method']!='diff-zstd'or new['store']in keep or not old or old['method']!='pin-zstd':continue
            if old['original_zstd']!=new['packed'] or any(old[k]!=new[k]for k in ('size','sha','transform','rel')):continue
            path=cold(archive,new['store']);ref=cold(archive,old['store'])
            assert path.parent==home and ref.parent==D/prior/'存储'/t
            block=path.stat()
            if block.st_nlink!=1 or block.st_uid!=os.getuid()or not archive.closed(path):continue
            assert stat.S_ISREG(block.st_mode) and archive.sha(path)==new['packed']
            assert not (D/v/new['rel']).exists()and not os.listxattr(path)
            assert shutil.disk_usage(home).free-ref.stat().st_size>304*2**30
            n=old['length']
            tail=path.with_suffix('.zst.tail')
            row=dict(new,method='pin-zstd',lead=old['lead'],lead_hash=old['lead_hash'],
                     length=n,original_zstd=new['packed'],packed=old['packed'])
            if 'tail_share'in old:
                part=old['tail_share']
                row['tail_share']=dict(part,name=tail.relative_to(archive.d).as_posix(),
                    mtime=block.st_mtime_ns,atime=block.st_atime_ns,mode=stat.S_IMODE(block.st_mode))
                n+=part['n'];tail=tail.with_suffix('.tail.part')
            assert tail.name==ref.name and 0<n<=block.st_size
            row['store']=tail.relative_to(archive.d).as_posix()
            with path.open('rb')as f,tail.open('xb')as g:
                f.seek(n);shutil.copyfileobj(f,g);g.flush();os.fsync(g.fileno())
            assert archive.sha(tail)==old['packed']
            # decode() validates the complete assembled compressed bytes,
            # full reconstructed data size and SHA256 of every raw byte.
            decode(archive,row)
            assert archive.closed(path) and path.stat().st_ino==block.st_ino and path.stat().st_nlink==1
            assert archive.sha(path)==new['packed']and archive.sha(ref)==old['packed']
            record[name]=row;archive.save(index,record)
            assert read(index)[name]==row
            path.unlink();total+=n;count+=1
    print(v,t,count,'repeated packed prefixes',round(total/2**20,2),'MiB',flush=True)
    merge(v,t,prior)
    print(round(shutil.disk_usage(D).free/2**30,3),'GiB remaining')
if __name__=='__main__':assert __debug__;repeat(*sys.argv[1:])
