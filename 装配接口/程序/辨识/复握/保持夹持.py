"""Matched mechanical counterexample: use one radial setpoint across
the main arc and verification in a renewed grip. Preserve all release
tests, safety limits and the existing gradual post-proof unload."""
import json,sys,datetime,ctypes,os,shutil
from pathlib import Path
here=Path(__file__).resolve().parent;sys.path[:0]=[str(here.parent),str(here.parent/'并行')]
from 续到撤手 import run,once,read,sha,table
def steady(code):
    return once(code,'tripod::fresh_proof=gap_deferred && j==verification;',
            'tripod::fresh_proof=gap_deferred && verification>=0 && (j==verification || j==verification+2);')
def common(code):
    code=once(code,'                if(flat_finish && turn && fresh_proof)nominal=19.6;\n','')
    return once(code,'                if(x.proof&&x.age>2.5){','''                // Preserve the registered radial target until the probe
                // has stopped, then taper it with the same unloading law.
                if(flat_finish && fresh_proof && (turn||x.proof))nominal=19.6;
                if(x.proof&&x.age>2.5){''')
def launch(d,v):
    tag='A_L09';src=d/'低载复证/A';old=src/'模型';target=d/'保持夹持/A';m=target/'模型'
    assert not m.exists() and shutil.disk_usage(d).free>313*2**30
    spec=read(src/'build.json')
    assert spec['probe']==sha(here/'低载复证.py')
    assert all(sha(old/k)==f for k,f in spec['source'].items())
    prev=table(src/tag/'trace.csv.regrasp');assert len(prev)==1
    assert prev[0]['valid']==prev[0]['balanced']==prev[0]['views']=='1'and prev[0]['work']==prev[0]['release']=='0'
    assert not table(src/tag/'trace.csv.events')
    shutil.copytree(old,m,ignore=shutil.ignore_patterns('bin','__pycache__','*.pyc'))
    for name,apply in [('control/load_guard.hpp',common),('finish/continuous.cpp',steady)]:
        f=m/name;f.write_text(apply(f.read_text()))
        spec['source'][name]=spec['changes'][name]=sha(f)
    spec.update(prior=sha(src/'build.json'),same_reference=sha(Path(__file__)))
    (target/'build.json').write_text(json.dumps(spec,indent=1,ensure_ascii=False)+'\n')
    q=dict(tag=tag,origin=sha(src/tag/'receipt.json'),controller=sha(target/'build.json'),prior=spec['prior'],station=253,
          candidate=spec['same_reference'],time=datetime.datetime.now(datetime.timezone.utc).isoformat(),
          change='renewed verification only. Hold 19.6 N radial target rather than switch to 0.55/(3 mu R) before unloading.',
          scored=False,require='same response until probe; unchanged independent release proof and guard; positive retained loads after withdrawal')
    with (v/'余隙/保持登记.json').open('x')as g:json.dump(q,g,indent=1);g.write('\n')
    os.chdir(m);run(m,src/'来源'/tag,target/tag,253)
    fn=ctypes.CDLL(None).fflush;fn.argtypes=[ctypes.c_void_p];fn.restype=ctypes.c_int
    if fn(None):raise OSError('native output')
    print(table(target/tag/'trace.csv.regrasp'))
if __name__=='__main__':assert __debug__;launch(*[Path(x).resolve()for x in sys.argv[1:]])
