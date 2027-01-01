"""Regression for complete stdio blocks in the postprocessing reader.
Synthetic tests have no role in assembly or acceptance.
"""
from 止推顺序 import *
def exercise():
    cases=0;reject=0
    for block in (512,4096,8192):
        step=block//math.gcd(block,72)
        for n in itertools.product([step,step+1,2*step],repeat=3):
            # Separate ranges make every channel/time pair unique.
            orig=[]
            for i,count in enumerate(n):
                b=np.arange(count*9,dtype='<u8').reshape(count,9)+i*1000000+1
                orig.append(b.tobytes())
            lengths=list(map(len,orig))
            opts=[[len(b)%block] if len(b)%block else [0,block] for b in orig]
            for tails in itertools.product(*opts):
                # Build raw bytes independently, rather than generating
                # the fixture from the production decoder's offsets.
                front=b''.join(b[:len(b)-t]for b,t in zip(orig,tails))
                end=b''.join(b[len(b)-t:]for b,t in reversed(list(zip(orig,tails))))
                wire=front+end
                def get(parts):return b''.join(wire[a:b]for a,b in parts)
                def good(i,parts):return get(parts)==orig[i]
                key,plan,retained=choose(lengths,block,good)
                assert b''.join(map(get,plan))==b''.join(orig)
                assert sum(hi-lo for spans in plan for lo,hi in spans)==len(wire)
                cases+=1
                wire=wire[:-1]+bytes([wire[-1]^1])
                try:choose(lengths,block,good)
                except ValueError:reject+=1
                else:raise AssertionError('bad witness')
    assert cases==reject
    d=paths('P66','C_L17')[2]
    a=read(d/'止推原始顺序.json')
    assert a['code']==sha(HERE/'止推顺序.py') and a['whole_final_blocks_retained']==[1]
    assert a['steps'][1]*72%a['block_bytes']==0
    write(d/'分块回读复验.json',dict(synthetic_layouts=cases,corrupt_examples_excluded=reject,
          decoder=a['code'],script=sha(Path(__file__)),measurement=sha(d/'止推原始顺序.json'),
          independent_timestamps=a['rows_checked'],unaltered_source=a['raw_sha']))
    print(cases,reject,a['rows_checked'])
if __name__=='__main__':assert __debug__;exercise()
