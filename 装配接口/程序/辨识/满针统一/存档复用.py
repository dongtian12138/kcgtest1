"""Deduplicate *after* separate runs have closed and scored. Match both
the complete compressed stream and every raw byte before freeing a copy.
Never used to launch, resume, score or change a controller trajectory.
No chain dependency. Direct earlier archives remain intact.
"""
from 公用 import *
import fcntl,stat
from concurrent.futures import ThreadPoolExecutor
def cold(archive,path):
    p=archive.d/path
    assert len(p.parts)>=len(D.parts)+4 and p.resolve()==p and p.is_relative_to(D)
    parts=p.relative_to(D).parts
    assert parts[0][0]=='P' and parts[0][1:].isdigit() and parts[1]=='存储'
    label=parts[2]
    if label.startswith('C_H'):
        from 独立来料 import templates
        assert label in templates
    else:assert label.startswith('C_L') and label[3:].isdigit()
    assert len(parts)==4
    return p

def decode(archive,row,target=None):
    if row['method']!='pin-zstd':return archive.unpack(row,target)
    if 'tail_share'in row:
        from 尾段无损 import unpack
        return unpack(archive,row,target)
    from 前缀字节 import parts
    lead=cold(archive,row['lead']);end=cold(archive,row['store'])
    assert sha(lead)==row['lead_hash'] and sha(end)==row['packed']
    assert lead.name.endswith('.zst') and end.name.endswith('.tail')
    assert lead.parent.name==end.parent.name and 0<row['length']<=lead.stat().st_size
    with sp.Popen(['zstd','-qdc'],stdin=sp.PIPE,stdout=sp.PIPE)as process,ThreadPoolExecutor(1)as worker:
        def send():
            with process.stdin as fd:return parts(lead,end,fd,row['length'])
        rebuilt=worker.submit(send)
        with process.stdout as fd:full=archive.coded(fd,target,row['transform'],True)
        assert rebuilt.result()==row['original_zstd'] and process.wait()==0
    assert full==(row['sha'],row['size'])

def merge(v,t,*base):
    from 封存 import archive,trial
    from 前缀字节 import prefix
    trial(v,t)
    target=D/v/'存储'/t;catalog=target/'清单.json'
    assert all(x.startswith('P') and x[1:].isdigit() and x!=v for x in base)
    # Physical identity, closure and direct-file dependencies matter.
    # A historical baseline may have closed before its long-term keeper.
    current=read(O/v/'定版.json')
    for x in base:
        trial(x,t);locked=read(O/x/'定版.json')
        assert (locked['model'],locked['baseline'])==(current['model'],current['baseline'])
    keepers={q['lead']for index in D.glob('P*/存储/C_[LH]??/清单.json')
             for q in read(index).values() if q.get('method')=='pin-zstd'}
    heads=[read(D/x/'存储'/t/'清单.json')for x in base]
    assert heads
    gain=0
    with (target/'操作锁').open('a')as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        table=read(catalog)
        for k,r in table.items():
            if r['method']!='diff-zstd' or r['store']in keepers:continue
            f=cold(archive,r['store'])
            assert f.parent==target
            a=f.stat()
            if a.st_nlink!=1 or a.st_size<2**20 or a.st_uid!=os.getuid() or not archive.closed(f):continue
            candidates=[]
            for x in heads:
                if k not in x or x[k]['method']!='diff-zstd':continue
                c=x[k];h=cold(archive,c['store'])
                n=prefix(h,f)
                if n>=1<<20:candidates.append((n,c))
            if not candidates:continue
            n,y=max(candidates,key=lambda q:q[0])
            assert sha(f)==r['packed']and shutil.disk_usage(D).free-a.st_size>304*2**30
            assert not (D/v/r['rel']).exists()
            tail=f.with_suffix('.zst.tail')
            with f.open('rb')as src,tail.open('xb')as sink:
                src.seek(n);shutil.copyfileobj(src,sink);sink.flush();os.fsync(sink.fileno())
            unit=dict(r,method='pin-zstd',lead=y['store'],lead_hash=y['packed'],length=n,original_zstd=r['packed'],
                store=tail.relative_to(archive.d).as_posix(),packed=sha(tail))
            decode(archive,unit)
            assert f.stat().st_ino==a.st_ino and archive.closed(f)and sha(f)==r['packed']and f.stat().st_nlink==1
            table[k]=unit;archive.save(catalog,table)
            f.unlink();gain+=n
    print(v,t,'shared',sum(x['method']=='pin-zstd'for x in table.values()),'save MiB',round(gain/2**20,2))
if __name__=='__main__':assert __debug__;merge(*sys.argv[1:])
