"""Read the transmitted command history in an action-boundary snapshot.
Only use the same column as the controller. No true pose or depth is
inspected. Supports S5's optional terminal engaged-starts trailer.
"""
import struct
from pathlib import Path
import numpy as np

def commands(f,actions,j):
    x=Path(f).read_bytes()
    assert 0<j<=len(actions) and struct.unpack_from('<II',x)==(0x4c425236,j)
    end=x.rfind(struct.pack('<I',0x4a424433))
    assert end>=j*24*8
    tail=x[end+4:]
    if tail:
        assert len(tail)==8
        code,mask=struct.unpack('<II',tail)
        assert code==0x4a333501 and 0<mask<=511
    a=np.frombuffer(x,dtype='<f8',offset=end-j*24*8,count=j*24).reshape(j,24)
    assert np.isfinite(a[:,16]).all()
    return {i:float(a[i,16]) for i,q in enumerate(actions[:j]) if int(q[0])==6}

def history(f,actions,j,local,known_before=None):
    v=commands(f,actions,j)
    checked=set()
    for row in local:
        if row['record']!='turn':continue
        i=int(row['index'])
        if i>=j:continue
        assert i in v and abs(v[i]-float(row['command_deg']))<1.e-8
        checked.add(i)
    if known_before is not None:
        assert sum(c<0 for k,c in v.items()if k not in checked)==known_before
    return sum(c<0 for c in v.values())
