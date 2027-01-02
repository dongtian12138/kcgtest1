"""Post-hoc, lossless sharing of interrupted **output** stream prefixes.
No links into inputs or checkpoints. No deletion of any scored output.
Verify the interrupted raw and zstd bytes before suppressing a duplicate.
The earlier compression ledger is left intact for exact reproduction."""
from 外部中断存档 import *
from 封存 import decode
from 断点无损重整 import trans
import fcntl,tempfile

class Limited:
    def __init__(self,total,out=None,encode=None):
        self.n=total;self.hasher=hashlib.sha256();self.dest=out;self.encode=encode
    def write(self,b):
        block=b[:self.n]
        if block:
            self.hasher.update(block);self.n-=len(block)
            if self.dest is not None:self.dest.write(block)
            if self.encode is not None:self.encode.write(block)
        return len(b)
    def confirm(self,item):
        assert self.n==0 and self.hasher.hexdigest()==item['sha']

class Compressor:
    def __init__(self,w,name):
        self.out=w;self.name=name;self.rem=bytearray()
        quantum=math.prod(archive.widths[name])
        self.size=4194304//quantum*quantum
    def write(self,b):
        self.rem.extend(b)
        while len(self.rem)>=self.size:
            self.out.write(trans(bytes(self.rem[:self.size]),self.name,False))
            del self.rem[:self.size]
    def finish(self):
        if self.rem:self.out.write(trans(bytes(self.rem),self.name,False))

def read_fresh(t,key,before,spec,out=None,encode=None):
    folder=D/GEN/'存储'/t;actual=read(folder/'清单.json')[key]
    assert actual['sha']==spec['source_sha']and before['size']<=actual['size']
    stream=Limited(before['size'],out,encode)
    decode(archive,actual,stream)
    stream.confirm(before)

def reproduce(t,key,before,ref,dest):
    with dest.open('xb')as z,sp.Popen(['zstd','-q','-T1','-7','-c'],stdin=sp.PIPE,stdout=z)as proc:
        with proc.stdin:
            enc=Compressor(proc.stdin,before['transform'])
            read_fresh(t,key,before,ref,encode=enc)
            enc.finish()
        assert proc.wait()==0;z.flush();os.fsync(z.fileno())
    return archive.sha(dest)==before['packed']

def work(t,op):
    home,out=locate(t)
    assert op in ('merge','test','restore','verify')
    prior=read(home/'压缩清单.json');folder=D/GEN/'存储'/t
    evidence=read(out/'重跑核对.json')
    assert evidence['fresh_registration']==sha(O/GEN/'记录'/t/'登记.json')
    assert not evidence['scored']and read(out/'信号摘要.json')['index']==sha(home/'压缩清单.json')
    assert (O/GEN/'记录'/t/'整程.json').is_file()
    scored=read(O/GEN/'记录'/t/'整程.json')
    assert not scored['short_verified'] or (O/GEN/'记录'/t/'保持60秒.json').is_file()
    keyfile=home/'原始记录前缀.json';total=0;n=0
    with (folder/'操作锁').open('a')as fd:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        shared=read(keyfile)if keyfile.exists()else{}
        current=read(folder/'清单.json')
        for k,row in prior.items():
            p=archive.d/row['store']
            assert p.resolve()==p and p.parent==home and p.suffix=='.zst'and row['method']=='diff-zstd'
            if op=='verify':
                if p.exists():archive.unpack(row)
                else:read_fresh(t,k,row,shared[k])
                n+=1;continue
            if op=='restore':
                if p.exists():archive.unpack(row);continue
                assert k in shared and shutil.disk_usage(home).free-row['size']>304*2**30
                y=p.with_name(p.name+'.restoring')
                assert reproduce(t,k,row,shared[k],y)
                y.rename(p);archive.unpack(row);n+=1;continue
            if k not in current or not evidence['streams'][k]['matched']or not p.exists():continue
            before=p.stat()
            if before.st_nlink!=1 or before.st_uid!=os.getuid()or not archive.closed(p):continue
            assert stat.S_ISREG(before.st_mode) and before.st_size>0
            assert shutil.disk_usage(home).free-before.st_size>304*2**30
            after=current[k]
            assert after['size']>=row['size']and after['method']=='diff-zstd'
            assert (archive.d/after['store']).resolve().parent==folder
            ref=dict(source_sha=after['sha'],old_sha=row['sha'],old_size=row['size'],original_packed=row['packed'])
            archive.unpack(row)
            with tempfile.TemporaryDirectory(dir=home)as tmp:
                if not reproduce(t,k,row,ref,Path(tmp)/'copy.zst'):continue
            if op=='merge':
                assert p.stat().st_ino==before.st_ino and p.stat().st_nlink==1 and archive.closed(p)
                assert archive.sha(p)==row['packed']and read(folder/'清单.json')[k]==after
                shared[k]=ref;archive.save(keyfile,shared)
                assert read(keyfile)[k]==ref
                p.unlink()
            total+=before.st_blocks*512;n+=1
            if op=='test':break
    print(t,op,n,round(total/2**30,3),'GiB verified, available',round(shutil.disk_usage(home).free/2**30,3))
if __name__=='__main__':
    assert __debug__
    work(sys.argv[1],sys.argv[2])
