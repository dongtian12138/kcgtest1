"""Deduplicate exact prefixes of closed compressed pilot streams only.
An archived stream is addressable by both raw and compressed checksums.
A prefix always points to a complete zstd object in the same generation.
No checkpoints, camera packets, controller assets, or grades are changed.
"""
from 公用 import *
import collections,fcntl,stat
from concurrent.futures import ThreadPoolExecutor

def checked(path):
    assert path.resolve()==path and path.is_relative_to(D) and path.parent.name=='试段存储'
    assert len(path.relative_to(D).parts)==3 and path.parent.parent.name.startswith('P')

def unpack(record,dest=None):
    from 封存 import archive
    if record['method']!='slice-zstd':return archive.unpack(record,dest)
    from 前缀字节 import parts
    header=archive.d/record['header'];tail=archive.d/record['store']
    for x in (header,tail):checked(x)
    assert header.parent==tail.parent and header.suffix=='.zst' and tail.suffix=='.tail'
    assert sha(header)==record['header_sha']and sha(tail)==record['packed']
    n=record['shared'];assert 0<n<=header.stat().st_size
    with sp.Popen(['zstd','-qdc'],stdin=sp.PIPE,stdout=sp.PIPE)as proc,ThreadPoolExecutor(1)as jobs:
        def supply():
            with proc.stdin as out:return parts(header,tail,out,n)
        event=jobs.submit(supply)
        with proc.stdout as f:full=archive.coded(f,dest,record['transform'],True)
        assert proc.wait()==0 and event.result()==record['object_sha']
        assert full==(record['sha'],record['size'])

def compact(v,op):
    from 封存 import archive
    from 前缀字节 import prefix
    assert v.startswith('P') and v[1:].isdigit()and op in ('merge','verify','survey')
    root=D/v/'试段存储';index=root/'清单.json'
    with (root/'操作锁').open('a')as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        ids=read(index);files=collections.defaultdict(list)
        for k,row in ids.items():files[row['store']].append(k)
        holding={x['header']for x in ids.values()if x['method']=='slice-zstd'}
        groups=collections.defaultdict(list);n=0;amount=0
        for store,label in files.items():
            row=ids[label[0]];p=archive.d/store;checked(p)
            if op=='verify':
                if row['method']=='slice-zstd':
                    unpack(row);n+=1;amount+=row['shared']
                continue
            if row['method']!='diff-zstd' or p.stat().st_size<2**20:continue
            assert all(ids[k]['sha']==row['sha']and ids[k]['packed']==row['packed']for k in label)
            with p.open('rb')as data:group=hashlib.sha256(data.read(65536)).hexdigest()
            groups[(row['transform'],group)].append((p.stat().st_size,store))
        for _,chunks in groups.items():
            if len(chunks)<2:continue
            for size,store in sorted(chunks,reverse=True)[1:]:
                if store in holding:continue
                top=max(chunks)[1];header=archive.d/top;src=archive.d/store
                count=prefix(header,src)
                if count<1<<20:continue
                entry=ids[files[store][0]];head=ids[files[top][0]]
                if op=='merge':
                    prev=src.stat()
                    if prev.st_nlink!=1 or prev.st_uid!=os.getuid()or not archive.closed(src):continue
                    assert stat.S_ISREG(prev.st_mode) and header.parent==src.parent==root
                    assert sha(src)==entry['packed']and sha(header)==head['packed']
                    assert shutil.disk_usage(D).free-size>304*2**30
                    path=src.with_suffix('.zst.tail');checked(path)
                    with path.open('xb')as out,src.open('rb')as data:
                        data.seek(count);shutil.copyfileobj(data,out);out.flush();os.fsync(out.fileno())
                    assert src.stat().st_size==count+path.stat().st_size
                    for key in files[store]:
                        rec=ids[key]
                        modified=dict(rec,method='slice-zstd',header=top,header_sha=head['packed'],shared=count,
                              object_sha=rec['packed'],store=path.relative_to(archive.d).as_posix(),packed=sha(path))
                        unpack(modified)
                        ids[key]=modified
                    archive.save(index,ids)
                    assert src.stat().st_ino==prev.st_ino and src.stat().st_nlink==1 and sha(src)==entry['packed'] and archive.closed(src)
                    src.unlink()
                n+=1;amount+=count
        print(v,op,n,round(amount/2**20,2),'MiB',round(shutil.disk_usage(D).free/2**30,2),flush=True)

if __name__=='__main__':
    assert __debug__
    for v in sys.argv[2:]:compact(v,sys.argv[1])
