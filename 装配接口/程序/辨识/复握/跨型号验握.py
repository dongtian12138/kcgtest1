"""One forward stroke on the independent full-pin C article. The single
control law is copied byte-for-byte from the TE pilot after its tests.
Starting state is from the earlier C camera-vetoed trial. No rescore."""
from pathlib import Path
import datetime,os,sys,shutil,json,ctypes
here=Path(__file__).resolve().parent
sys.path[:0]=[str(here.parent),str(here.parent/'并行')]
from 续到撤手 import run,once,sha,read,table
def pilot(e,v):
    dst=e/'恒握/C';old=e/'静置/C';src=old/'模型';t='C_L01';saved=old/t
    te=e/'对槽同姿/carry/模型';official=e/'对槽/TE/模型'
    g='control/load_guard.hpp';a='finish/continuous.cpp'
    assert sha(src/g)==sha(official/g)
    trigger=read(v/'对槽/传力比较.json');candidate=trigger['carry'];before=trigger['paired']
    assert not candidate['alarm'] and candidate['retained_since_turn_mm']>before['retained_since_turn_mm']
    assert max(candidate['max_fingers_N'])<=max(max(before['shots'][k]['peak_N'])for k in ('223','225'))
    assert read(v/'对槽/恢复核对.json')['same']
    ref=read(old/'build.json');decl=read(saved/'receipt.json');station=decl['station']
    assert station==118 and decl['build']==sha(old/'build.json') and not decl['scored']
    assert all(sha(src/k)==s for k,s in ref['source'].items())
    record=old/'来源'/t;assert sha(record/'manifest.json')==decl['source']
    assert sha(record/'finish/trajectory.csv.at_118')==sha(saved/'trace.csv.at_118')
    m=dst/'模型'
    assert shutil.disk_usage(e).free>313*2**30 and not dst.exists()
    shutil.copytree(src,m,ignore=shutil.ignore_patterns('bin','__pycache__','*.pyc'))
    shutil.copyfile(te/g,m/g);assert sha(m/g)==read(te.parent/'build.json')['source'][g]
    marker='    for(int j=at;j<count;j++){'
    (m/a).write_text(once((src/a).read_text(),marker,marker+'\n        if(j==at+6)return; // recording endpoint only, after release judgement'))
    for k in [g,a]:ref['source'][k]=ref['changes'][k]=sha(m/k)
    ref.update(guard_transfer=sha(te.parent/'build.json'),parent_build=sha(old/'build.json'),endpoint_only=True,program=sha(Path(__file__)))
    (dst/'build.json').write_text(json.dumps(ref,indent=1,ensure_ascii=False)+'\n')
    o=v/'恒握';o.mkdir(exist_ok=True,parents=True)
    with (o/'登记.json').open('x')as b:
        json.dump(dict(tag=t,starting=station,last=station+5,previous=sha(saved/'receipt.json'),guard=sha(m/g),experiment=sha(dst/'build.json'),
            registration=datetime.datetime.now(datetime.timezone.utc).isoformat(),source=sha(Path(__file__)),scored=False,
            goal='increase retained feed and reduce highest digit peak with no flange or guard interference; keep original decision independent'),
            b,indent=1);b.write('\n')
    os.chdir(m)
    run(m,record,dst/t,station)
    fn=ctypes.CDLL(None).fflush;fn.argtypes=[ctypes.c_void_p];fn.restype=ctypes.c_int
    if fn(None):raise OSError('history flush')
    print(table(dst/t/'trace.csv.regrasp'))
if __name__=='__main__':
    assert __debug__;pilot(*[Path(a).resolve()for a in sys.argv[1:]])
