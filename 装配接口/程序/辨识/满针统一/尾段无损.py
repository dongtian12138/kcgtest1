"""Factor repeated compressed bytes after separate, fully reviewed runs.
A reference is always a direct physical file, never another catalog lookup
or a chain. Reconstruct and verify BOTH old compressed objects and all raw
bytes before releasing temporary space. 'restore' splits local tails again.
This affects closed storage only, never a simulation or its scoring inputs."""
from 公用 import *
from 存档复用 import cold
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
import fcntl,stat

def join(parts,target=None):
    full=hashlib.sha256()
    for p,n in parts:
        with p.open('rb')as f:
            while n:
                b=f.read(min(1024*1024,n));assert b
                full.update(b)
                if target is not None:target.write(b)
                n-=len(b)
    return full.hexdigest()

def tail(archive,r):
    extra=r['tail_share']
    a=cold(archive,extra['direct']);b=cold(archive,r['store'])
    assert a.parent.name==b.parent.name and b.name==a.name+'.part'
    assert a.name.endswith('.zst.tail')and sha(a)==extra['digest'] and sha(b)==r['packed']
    assert 0<extra['n']<=a.stat().st_size
    assert extra['size']==extra['n']+b.stat().st_size
    pair=[(a,extra['n']),(b,b.stat().st_size)]
    assert join(pair)==extra['original']
    return pair

def unpack(archive,r,target=None):
    assert r['method']=='pin-zstd'
    p=cold(archive,r['lead']);pair=tail(archive,r)
    assert p.name.endswith('.zst')and sha(p)==r['lead_hash']
    assert p.parent.name==pair[0][0].parent.name and 0<r['length']<=p.stat().st_size
    with sp.Popen(['zstd','-qdc'],stdin=sp.PIPE,stdout=sp.PIPE)as job,ThreadPoolExecutor(1) as worker:
        def send():
            with job.stdin as out:return join([(p,r['length']),*pair],out)
        h=worker.submit(send)
        with job.stdout as stream:raw=archive.coded(stream,target,r['transform'],True)
        assert job.wait()==0 and h.result()==r['original_zstd']
    assert raw==(r['sha'],r['size'])

def entries(limit):
    from 封存 import archive,trial
    for ledger in sorted(D.glob('P*/存储/C_L??/清单.json')):
        v,t=ledger.parts[-4],ledger.parts[-2]
        if int(v[1:])>limit or t=='C_L01':continue
        rows=read(ledger)
        matches=[(name,z)for name,z in rows.items()if z['method']=='pin-zstd']
        if not matches:continue
        trial(v,t)
        for name,z in matches:
            p=cold(archive,z['store'])
            assert p.parent==ledger.parent and p.is_file()and p.stat().st_uid==os.getuid()
            yield ledger,name,z,p

def pairs(limit):
    from 封存 import archive  # installs the private in-tree archive helpers
    from 前缀字节 import prefix
    groups=defaultdict(list);fixed=set()
    # Include all existing references even if the caller requests an
    # earlier subset. Never convert a previously chosen reference.
    for f in D.glob('P*/存储/C_L??/清单.json'):
        fixed.update(r['tail_share']['direct']for r in read(f).values()if 'tail_share'in r)
    for f,key,r,p in entries(limit):
        if 'tail_share'in r or p.stat().st_size<1024**2:continue
        with p.open('rb')as stream:part=hashlib.sha256(stream.read(32768)).hexdigest()
        groups[p.parent.name,key,p.name,part].append((f,key,r,p))
    for items in groups.values():
        if len(items)<2:continue
        items.sort(key=lambda q:(q[2]['store']in fixed or q[3].stat().st_nlink>1,q[3].stat().st_size),reverse=True)
        prior=items[0]
        for f,k,r,p in items[1:]:
            if r['store']in fixed or p.stat().st_nlink!=1:continue
            used=prefix(prior[3],p)
            if used>=1024**2:yield f,k,r,p,prior,used

def transform(cmd,limit):
    from 封存 import archive
    size=0;count=0
    if cmd in ('verify','restore'):
        for f,k,r,p in entries(limit):
            if 'tail_share'not in r:continue
            with (f.parent/'操作锁').open('a')as lock:
                fcntl.flock(lock,fcntl.LOCK_EX);doc=read(f);assert doc[k]==r
                unpack(archive,r)
                x=r['tail_share']
                if cmd=='restore':
                    result=cold(archive,x['name'])
                    assert not result.exists()and result.parent==p.parent and archive.closed(p)
                    safety(D,304+x['size']/2**30)
                    with result.open('xb')as fp:
                        assert join(tail(archive,r),fp)==x['original']
                        fp.flush();os.fsync(fp.fileno())
                    assert sha(result)==x['original']
                    os.chmod(result,x['mode']);os.utime(result,ns=(x['atime'],x['mtime']))
                    old=dict(r,packed=x['original'],store=x['name']);del old['tail_share']
                    doc[k]=old;archive.save(f,doc)
                    assert sha(p)==r['packed'] and p.stat().st_nlink==1
                    p.unlink()
                count+=1;size+=x['n']
                if count%25==0:print(cmd,count,round(size/2**30,3),flush=True)
    else:
        assert cmd in ('plan','pack')
        for f,k,r,p,prior,n in pairs(limit):
            head=prior[3];stamp=prior[2]
            if cmd=='pack':
                with (f.parent/'操作锁').open('a')as lock:
                    fcntl.flock(lock,fcntl.LOCK_EX);doc=read(f)
                    assert doc[k]==r and read(prior[0])[k]==stamp
                    st=p.stat();assert st.st_nlink==1 and archive.closed(p)
                    assert head!=p and sha(head)==stamp['packed'] and sha(p)==r['packed']
                    assert not(D/f.parts[-4]/r['rel']).exists()
                    suffix=p.with_name(p.name+'.part')
                    assert not suffix.exists() and not os.listxattr(p)
                    safety(D,304+(st.st_size-n)/2**30)
                    with p.open('rb')as source,suffix.open('xb')as end:
                        source.seek(n);shutil.copyfileobj(source,end);end.flush();os.fsync(end.fileno())
                    share=dict(direct=stamp['store'],digest=stamp['packed'],n=n,name=r['store'],
                               original=r['packed'],size=st.st_size,atime=st.st_atime_ns,
                               mtime=st.st_mtime_ns,mode=stat.S_IMODE(st.st_mode))
                    entry=dict(r,tail_share=share,store=suffix.relative_to(archive.d).as_posix(),packed=sha(suffix))
                    unpack(archive,entry)
                    assert p.stat().st_ino==st.st_ino and p.stat().st_nlink==1 and archive.closed(p)and sha(p)==r['packed']
                    doc[k]=entry;archive.save(f,doc)
                    assert read(f)[k]==entry
                    p.unlink()
            count+=1;size+=n
            if count%15==0:print(cmd,count,round(size/2**30,3),flush=True)
    print(cmd,count,round(size/2**30,3),'GiB, free',round(shutil.disk_usage(D).free/2**30,3))
if __name__=='__main__':
    assert __debug__
    with (D/'归档公共段.lock').open('a')as fp:
        fcntl.flock(fp,fcntl.LOCK_EX|fcntl.LOCK_NB)
        transform(sys.argv[1],int(sys.argv[2]))
