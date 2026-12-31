"""A force-limited wrist request. The measured hand can lag a stationary
goal while continuing to load the part. Give up only the *positive* lag in
the commanded turn. The existing pressure guard and plant are unchanged."""
from pathlib import Path
import sys,datetime,shutil,os,ctypes
from 封版 import sha,read,write
from 续到撤手 import once,run,table
from 比对实参 import report
def unwind(s):
    k='                    previous_ramp=ramp;\n                    ramp-=removed;'
    return once(s,k,'''                    previous_ramp=ramp;
                    // A stationary reference can still be ahead of the
                    // wrist. Only cancel the untracked part of this stroke
                    // above the original soft limit. Keep the nominal rate
                    // and use the existing 45-ms force-filter time scale.
                    const double hot=tripod::max3(reg.model.risk);
                    const double grade=std::clamp((hot-26.2)/(tripod::limit-26.2),0.,1.);
                    const double behind=std::max(0.,(sensor.q[5]-a.goal[5])/rad);
                    const double take=std::min({std::max(0.,ramp-removed),
                        dt/r[1],dt*behind/(.045*r[2])});
                    removed+=grade*take;
                    ramp-=removed;''')
def bench(U,v,tag,at):
    root=U/'减速诊断'/v/tag/str(at);base=root/'original';src=root/'来源'/tag;dst=root/'lag'
    p=report/v/'减速对照';name=tag+'_'+str(at);ref=p/(name+'_结果.json');doc=read(ref)
    assert doc['total']>0 and doc['measured']['lead']['events']
    reg=read(p/(name+'_登记.json'))
    assert sha(src/'manifest.json')==reg['baseline']and all(sha(src/k)==h for k,h in reg['source_files'].items())
    assert sha(base/'build.json')==reg['pilot']['original']['build']and shutil.disk_usage(U).free>309*2**30
    m=dst/'模型';shutil.copytree(base/'模型',m,ignore=shutil.ignore_patterns('bin','__pycache__','*.pyc'))
    (m/'bin').mkdir()
    for path in (base/'模型/bin').glob('*.bvh'):(m/'bin'/path.name).symlink_to(path.resolve())
    b=read(base/'build.json');assert all(sha(m/n)==h for n,h in b['source'].items())
    k='finish/continuous.cpp';(m/k).write_text(unwind((m/k).read_text()))
    b['source'][k]=b['changes'][k]=sha(m/k)
    write(dst/'build.json',b)
    write(p/(name+'_余量登记.json'),dict(index=at,case=tag,version=v,record=sha(ref),source=sha(Path(__file__)),
         basis=sha(base/'build.json'),build=sha(dst/'build.json'),unmodified_guard=sha(m/'control/load_guard.hpp'),
         needs='Lower peak and exposure with retained positive physical stop and thread load, no new alarm or flange force.',
         criterion='Strictly local diagnostic. No vote or withdrawal allowed.',recorded=datetime.datetime.now(datetime.timezone.utc).isoformat()))
    os.chdir(m);run(m,src,dst/'记录',at)
    flush=ctypes.CDLL(None).fflush;flush.argtypes=[ctypes.c_void_p];flush.restype=ctypes.c_int
    if flush(None):raise OSError('flush')
    print(table(dst/'记录/trace.csv.events'))
if __name__=='__main__':assert __debug__;bench(Path(sys.argv[1]),sys.argv[2],sys.argv[3],int(sys.argv[4]))
