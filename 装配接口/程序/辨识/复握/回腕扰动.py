"""Single-factor falsification trial. Start at the already confirmed primary
turn and regrasp just inside the measured corridor. No change to the plant,
limit, decision code, pickup settings, phase of the ring or optical noise."""
from pathlib import Path
import hashlib,os,json,sys,shutil
here=Path(__file__).resolve().parent
sys.path[:0]=[str(here.parent),str(here.parent/'并行')]
from 整程 import sha,read
from 几何 import once
def prepare(src,dst):
    record=read(src.parent/'build.json');assert not dst.exists()
    assert sha(src/'finish/continuous.cpp')==record['source']['finish/continuous.cpp']
    assert shutil.disk_usage(src).free>312*2**30
    shutil.copytree(src,dst,ignore=shutil.ignore_patterns('bin','*.pyc','__pycache__'))
    f=dst/'finish/continuous.cpp'
    key='            window_start=channel.center+sense*.5*r[7]*rad;'
    f.write_text(once(f.read_text(),key,key+'''
            // Counterfactual shift of two 0.1-degree wrist packets, open hand only.
            if(verification>=0 && j==verification-7){
                if(r[7]<17.5+.2)throw std::runtime_error("insufficient open corridor");
                window_start-=sense*.2*rad;
            }'''))
    for k,v in record['source'].items():
        if k!='finish/continuous.cpp':assert sha(dst/k)==v,k
    record['source']['finish/continuous.cpp']=record['changes']['finish/continuous.cpp']=sha(f)
    record.update(counterfactual_deg=.2,parent=sha(src.parent/'build.json'),generator=sha(Path(__file__)))
    (dst.parent/'build.json').write_text(json.dumps(record,indent=1,ensure_ascii=False)+'\n')
if __name__=='__main__':
    assert __debug__;prepare(*[Path(p).resolve()for p in sys.argv[1:3]])
