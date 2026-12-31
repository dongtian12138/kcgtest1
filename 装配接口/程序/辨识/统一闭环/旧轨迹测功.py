"""Recompute historic pressure and work inputs using the exact locked
generator, without touching the original comparison files."""
from 支点 import *
import 单次做功 as m
def replay(u):
    folder=OUT/'整脉冲复核';folder.mkdir(exist_ok=True)
    old=OUT/'整脉冲反证'
    with tempfile.TemporaryDirectory()as tmp:
        stage=Path(tmp)
        m.OUT=stage
        shutil.copyfile(OUT/'标尺.json',stage/'标尺.json')
        for v in ('V10','G11'):
            m.check(u,v)
            for f in sorted((stage/'整脉冲反证'/v).glob('A_L*.json')):
                p=old/v/f.name;a=read(p);b=read(f)
                assert b==dict(a,method=sha(HERE/'单次做功.py')),(v,f.name,list(k for k in a if a[k]!=b[k]))
                write(folder/v/f.name,dict(reproduction=b,original=sha(p),code=sha(Path(__file__))))
if __name__=='__main__':assert __debug__;replay(Path(sys.argv[1]).resolve())
