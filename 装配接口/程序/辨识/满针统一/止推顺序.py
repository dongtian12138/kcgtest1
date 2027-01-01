"""Decode the three append-mode writers without using any rerun as a key.
Only accept full, unchanged byte ranges whose stamps and step sizes agree
with every independently recorded finger sample. Keep original files intact."""
from 进度 import *
import tempfile,contextlib,itertools
def byte_maps(counts,block):
    """The last write can fill stdio's buffer exactly. A filled buffer
    need not be flushed until the next write or stream close. Only whole
    blocks at such boundaries are ambiguous; never edit bytes inside a row.
    """
    assert len(counts)==3 and min(counts)>0 and block%8==0
    def layout(heads):
        offsets=np.cumsum([0]+heads).tolist()
        loc=offsets[-1];out=[]
        for k in range(2,-1,-1):
            end=loc+counts[k]-heads[k]
            out.append([[offsets[k],offsets[k+1]],[loc,end]])
            loc=end
        assert loc==sum(counts)
        return list(reversed(out))
    yield 'native',layout(counts),[]
    # Whether the last writer retains its tail is immaterial since it
    # closes first. Do not claim two interpretations for that split.
    exact=[i for i,n in enumerate(counts[:-1])if n%block==0]
    for n in range(len(exact)+1):
        for group in itertools.combinations(exact,n):
            heads=[c-c%block-(block if k in group else 0) for k,c in enumerate(counts)]
            yield 'full blocks followed by tails in reverse stream-close order',layout(heads),list(group)
def choose(counts,block,valid):
    for name,order,held in byte_maps(counts,block):
        if all(valid(k,span)for k,span in enumerate(order)):
            return name,order,held
    raise ValueError('No exact whole-stream layout agrees with every independent timestamp')
@contextlib.contextmanager
def aligned(v,t):
    p,g,o=paths(v,t);file=g/'bearing.f64'
    streams=[raw(g/(str(k)+'.f64'),22)for k in range(3)]
    n=[len(u)for u in streams]
    assert min(n)>0 and file.stat().st_size==72*sum(n)
    assert all((g/(str(k)+'.f64')).stat().st_size==n[k]*176 for k in range(3))
    block=file.stat().st_blksize
    assert block%8==0 and block>=72
    u=np.memmap(file,'<u8','r')
    source=sha(file)
    def part(spans):
        return np.concatenate([u[i//8:j//8]for i,j in spans]).view('<f8').reshape(-1,9)
    def proper(k,b):
        return (len(b)==n[k] and np.array_equal(b[:,0].view('u8'),streams[k][:,0].view('u8'))
             and np.all(b[:,1]==1./(7680 if k==2 else 1920))and np.all(np.diff(b[:,0])>0))
    name,order,held=choose([q*72 for q in n],block,lambda k,spans:proper(k,part(spans)))
    # Byte coverage must be disjoint and exhaustive, including split rows.
    covered=sorted((i,j)for spans in order for i,j in spans if i<j)
    assert covered[0][0]==0 and covered[-1][1]==len(u)*8
    assert all(covered[i-1][1]==covered[i][0]for i in range(1,len(covered)))
    assert shutil.disk_usage(D).free-file.stat().st_size>304*2**30
    with tempfile.TemporaryDirectory(dir=D/v)as temp:
        path=Path(temp)/file.name
        with path.open('xb')as f:
            for k,span in enumerate(order):
                a=part(span);assert proper(k,a),k
                f.write(a.tobytes())
        assert path.stat().st_size==file.stat().st_size and sha(file)==source
        data=dict(trial=t,version=v,steps=n,block_bytes=block,rows_checked=sum(n),all_stamps_match=True,
            raw_sha=source,chronological_sha=sha(path),data_bytes=path.stat().st_size,
            stages_byte_intervals=order,reference_clock=[sha(g/(str(k)+'.f64'))for k in range(3)],
            alignment=name,whole_final_blocks_retained=held,
            original_unchanged=True,code=sha(Path(__file__)))
        write(o/'止推原始顺序.json',data)
        yield path
    assert sha(file)==source
