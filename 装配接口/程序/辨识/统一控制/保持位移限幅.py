"""Counterfactual at a repeat grip. Apply the existing flat-face displacement
ceiling through the loaded pause and probe as well as the nominal turn. No
new parameter, no change to work, evidence, contact, sensor or protection."""
from pathlib import Path
import sys,shutil,os,ctypes,datetime
from 封版 import read,write,sha
from 续到撤手 import once,run,table
from 比对实参 import report
def control(s):
    return once(s,'                    if(!x.late && turn){',
        '                    if(!x.late && (turn || (flat_finish && (x.close || x.proof)))){')
def run_arm(U,v,tag):
    root=U/'同握'/v/tag;src=root/'traction';dst=root/'continuous';m=dst/'模型'
    doc=report/v/'同握'/tag;ref=read(doc/'登记.json');at=ref['station']
    t=U/v/'新策略/联试整程/整程'/tag
    assert (src/'记录/receipt.json').is_file()and sha(t/'manifest.json')==ref['manifest']
    assert ref['paths']['traction']['build']==sha(src/'build.json')
    alarm=table(src/'记录/trace.csv.events')
    assert int(alarm[0]['index'])==at+2 and int(alarm[0]['event'])==2
    assert not m.exists()and not(doc/'停顿登记.json').exists()
    source=src/'模型';assert shutil.disk_usage(U).free>311*2**30
    shutil.copytree(source,m,ignore=shutil.ignore_patterns('bin','__pycache__','*.pyc'))
    (m/'bin').mkdir()
    for p in (source/'bin').glob('*.bvh'):(m/'bin'/p.name).symlink_to(p.resolve())
    lock=read(src/'build.json');k='control/load_guard.hpp'
    assert all(sha(m/n)==d for n,d in lock['source'].items())
    (m/k).write_text(control((m/k).read_text()));lock['source'][k]=lock['changes'][k]=sha(m/k)
    write(dst/'build.json',lock)
    write(doc/'停顿登记.json',dict(tag=tag,version=v,station=at,source=sha(doc/'登记.json'),program=sha(Path(__file__)),
          preceding=sha(src/'记录/receipt.json'),alarm=sha(src/'记录/trace.csv.events'),cpp=ref['paths']['traction']['cpp'],
          build=sha(dst/'build.json'),guard=sha(m/k),from_tray=False,counts_toward_success=False,
          trial='Keep the same stored-closure limit through the flat pause and proof. Check every prior physical step, events, balance, work and release.',
          registered=datetime.datetime.now(datetime.timezone.utc).isoformat()))
    os.chdir(m);run(m,t,dst/'记录',at)
    flush=ctypes.CDLL(None).fflush
    flush.argtypes=[ctypes.c_void_p];flush.restype=ctypes.c_int
    if flush(None):raise OSError('flush')
    print(table(dst/'记录/trace.csv.regrasp'))
if __name__=='__main__':
    assert __debug__;run_arm(Path(sys.argv[1]).resolve(),*sys.argv[2:])
