"""Bind the two 5 N interventions to the actual same stationary opening."""
import csv,sys,json,hashlib
from pathlib import Path
import numpy as np
from 同起点 import table,read,sha
def check(root,dst):
    v=dst/'同起点';spec=read(v/'参照/C_L01.json')
    a=root/'测高/C_L01/lower';b=root/'握位/C_L01/lower5';c=root/'握位/C_L01/rib5'
    assert read(b/'policy.json')['station']==sha(c/'trace.csv.at_130')
    assert read(b/'policy.json')['lib']==read(c/'policy.json')['lib']
    def start(p,j):return sum(int(row['steps'])for row in table(p/'trace.csv.forces')if int(row['index'])<j)
    first=start(a,130);last=start(a,133)
    assert first==start(c,130) and last==start(c,133) and last-first==start(b,133)
    output=dict(case='C_L01',first=first,from_open=last-first,inputs=[sha(p/'trace.csv.forces')for p in (a,b,c)],
        code=sha(Path(__file__)),source_checkpoint=sha(c/'trace.csv.at_130'),registers=sha(c/'trace.csv.at_130.registers'),streams={})
    for name,q in spec['streams'].items():
        def stream(p):return np.memmap(p/name,'<f8','r').reshape(-1,q['cols'])
        s=q['stride'];u,w=first//s,last//s
        x,y,z=map(stream,(a,b,c))
        def equal(i,j):
            assert i.tobytes()==j.tobytes()
            return dict(count=len(i),hash=hashlib.sha256(i.tobytes()).hexdigest())
        shared=equal(x[:u],z[:u])
        load_only=equal(x[u:w],y[:w-u])
        if name=='trace.csv.guard':
            # 'late' is the surface model selector, even during sampling.
            r=np.delete(y[:w-u],8,axis=1);t=np.delete(z[u:w],8,axis=1)
            changed=np.where(np.any(r!=t,axis=1))[0]
        else:changed=np.where(np.any(y[:w-u]!=z[u:w],axis=1))[0]
        count=int(changed[0])if len(changed)else w-u
        output['streams'][name]=dict(before=shared,restart=load_only,common_after=count)
    path=v/'同一开手读取.json';path.write_text(json.dumps(output,ensure_ascii=False,allow_nan=False,indent=1)+'\n')
    print(first,last-first,output['streams']['trace.csv.poses']['common_after'])
if __name__=='__main__':
    if not __debug__:raise SystemExit('requires assertions')
    check(*map(Path,sys.argv[1:]))
