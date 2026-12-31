"""A failed work test with noise-resolved hand clearance leaves no proof.
Use the one existing reacquisition slot to start an independent pair again.
No true depth, branch label, extra travel, force retuning or new acceptance."""
from pathlib import Path
import sys,os,ctypes,datetime,json,shutil
from 封版 import ad,read,write,sha
from 同握复证 import resume,run,table,once
from 比对实参 import report
def continue_after_no_work(code):
    p="""            // Reopen the search only on two positive gap measurements,
            // a fully valid transfer, useful work and available actions.
            // Neither an unseen surface nor elapsed time can authorize this.
            const bool renew=retry && positive_gap && complete && !reg.active &&
                !bridge.bad && !gap_deferred && j+16<count-10;"""
    return once(code,p,"""            // A clean, fully released hand can start another grip. The old
            // pair is discarded. A guard intervention, missing views,
            // unresolved load or insufficient reserve still requires a stop.
            const bool unloaded=ordinary && views==1 && valid && robust && !work &&
                !ambiguous && !uncertain && !altered_probe && !reject_traction &&
                !confirm_once && !ok && !second;
            const bool renew=((retry && positive_gap && complete) || (unloaded && j+31<count-10)) &&
                !reg.active && !bridge.bad && !gap_deferred && j+16<count-10;""")
def trial(U,v,tag):
    area=U/'同握'/v/tag;src=area/'replay';dst=area/'renew';m=dst/'模型'
    doc=report/v/'同握'/tag;ref=read(doc/'登记.json');at=ref['station']
    t=U/v/'新策略/联试整程/整程'/tag;pair=read(doc/'同起点记录.json')
    assert all(r['steps']>0 for r in pair['common'].values())and len(pair['common'])==8
    a=pair['trials']['replay'];assert not a['authorized']and not a['events']
    z=a['proof'][-1];assert z['valid']==z['balanced']==z['views']==z['repeat']=='1'and z['work']==z['original']==z['ambiguous']=='0'
    assert sha(t/'manifest.json')==ref['manifest']and sha(t/f'finish/trajectory.csv.at_{at}')==ref['marker']
    old=(U/v/'新策略/联试整程/A/模型').resolve()
    assert not dst.exists() and not(doc/'复握登记.json').exists()and shutil.disk_usage(U).free>306*2**30
    shutil.copytree(old,m,ignore=shutil.ignore_patterns('bin','__pycache__','*.pyc','*.log'))
    (m/'bin').mkdir()
    for p in (old/'bin').glob('*.bvh'):(m/'bin'/p.name).symlink_to(p)
    b=read(old.parent/'build.json');k='finish/continuous.cpp'
    assert all(sha(m/n)==h for n,h in b['source'].items())
    code=continue_after_no_work((old/k).read_text());(m/k).write_text(resume(code))
    b['source'][k]=b['changes'][k]=sha(m/k)
    write(dst/'build.json',b)
    write(doc/'复握登记.json',dict(tag=tag,version=v,station=at,source=sha(doc/'登记.json'),program=sha(Path(__file__)),
          preceding=sha(doc/'同起点记录.json'),build=sha(dst/'build.json'),guard=sha(m/'control/load_guard.hpp'),start=ref['marker'],
          from_tray=False,counts_toward_success=False,trial='Same force and motion. Expire an unresolved pair, regrasp once only after an unloaded, valid hand with adequate reserve and insufficient work. Never permit on this action.',
          registered=datetime.datetime.now(datetime.timezone.utc).isoformat()))
    os.chdir(m);run(m,t,dst/'记录',at)
    flush=ctypes.CDLL(None).fflush;flush.argtypes=[ctypes.c_void_p];flush.restype=ctypes.c_int
    if flush(None):raise OSError('flush')
    print(table(dst/'记录/trace.csv.regrasp'))
if __name__=='__main__':
    assert __debug__;trial(Path(sys.argv[1]).resolve(),*sys.argv[2:])
