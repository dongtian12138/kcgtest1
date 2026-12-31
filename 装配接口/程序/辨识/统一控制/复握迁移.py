"""Apply the same candidate to another archived, previously unseen failure
of the *frozen* motion profile. Isolated regrip diagnostic only."""
from pathlib import Path
import sys,shutil,os,datetime,ctypes
from 封版 import ad,read,write,sha
from 同握复证 import change,resume,run,table,once
from 保持位移限幅 import control
from 比对实参 import report
def candidate(s):
    s=change(s)
    # Limit stored closure over the full verification sequence, including
    # the 250 ms stationary segment; outside verification nothing changes.
    return once(s,'verification>=0 && (j==verification || j==verification+2);',
           'verification>=0 && j>=verification && j<=verification+2;')
def guard(s):
    return once(control(s),'(flat_finish && (x.close || x.proof))','(flat_finish && fresh_proof && (x.close || x.proof))')
def prepare(U,v,tag):
    root=U/v/'新策略/联试整程';old=(root/'A/模型').resolve();t=root/'整程'/tag
    folder=report/v/'同握'/tag;area=U/'同握'/v/tag;src=report/v/'地面/整程'/(tag+'.json')
    a=read(src);h=read(t/'manifest.json')
    assert a['receipt']['trial_manifest']==sha(t/'manifest.json')and not a['mechanical_observation']and not a['passed']
    assert a['grade']in ('STOP_UNRESOLVED','INCOMPLETE')
    first,second=a['regrasp'][-2:];at=int(second['turn'])
    assert first['original']==second['repeat']=='1'and first['release']==first['repeat']=='0'
    assert int(first['open'])+10==at and int(first['turn'])+15==at
    assert not any(int(i['reacquire']) for i in a['gap'])
    assert all(a['qualification'][-2][k]=='0'for k in ('prior','request_support','stop','retry','reverse_count'))
    assert all(sha(t/k)==h[k]for k in ['start/live.mjb','start/arm.mjb','finish/request.json',f'finish/trajectory.csv.at_{at}'])
    assert not folder.exists()and not area.exists()and shutil.disk_usage(U).free>306*2**30
    folder.mkdir(exist_ok=False,parents=True);area.mkdir(exist_ok=False,parents=True)
    paths={}
    for arm in ('replay','continuous'):
        branch=area/arm;m=branch/'模型';cpp='finish/continuous.cpp';reg='control/load_guard.hpp'
        shutil.copytree(old,m,ignore=shutil.ignore_patterns('bin','__pycache__','*.pyc','*.log'))
        (m/'bin').mkdir()
        for p in (old/'bin').glob('*.bvh'):(m/'bin'/p.name).symlink_to(p)
        b=read(old.parent/'build.json')
        assert all(sha(m/k)==u for k,u in b['source'].items())
        s=once(resume((old/cpp).read_text()),'j==at+51','j==at+6')
        if arm=='continuous':
            s=candidate(s);(m/reg).write_text(guard((old/reg).read_text()))
        (m/cpp).write_text(s)
        for k in (cpp,reg):b['source'][k]=b['changes'][k]=sha(m/k)
        write(branch/'build.json',b)
        paths[arm]=dict(build=sha(branch/'build.json'),cpp=sha(m/cpp),guard=sha(m/reg))
    note=dict(program=sha(Path(__file__)),tag=tag,version=v,station=at,paths=paths,manifest=sha(t/'manifest.json'),original=sha(src),
        marker=h[f'finish/trajectory.csv.at_{at}'],from_tray=False,counts_toward_success=False,registered=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        interventions=['same regrasp traction as V7 test','retain flat drive limit across the whole verification'],
        objective='Reproduce the original physical suffix first. Compare alarms, support, drive, load, release. Not an assembly.')
    write(folder/'登记.json',note);print('ready',v,tag,at,paths)
def launch(U,v,tag,op):
    d=report/v/'同握'/tag;h=read(d/'登记.json');r=U/'同握'/v/tag/op;m=r/'模型'
    t=U/v/'新策略/联试整程/整程'/tag;at=h['station']
    assert sha(Path(__file__))==h['program']and h['manifest']==sha(t/'manifest.json')
    assert h['marker']==sha(t/f'finish/trajectory.csv.at_{at}')
    assert h['paths'][op]['build']==sha(r/'build.json')
    assert all(sha(m/k)==u for k,u in read(r/'build.json')['source'].items())
    os.chdir(m);run(m,t,r/'记录',at)
    flush=ctypes.CDLL(None).fflush;flush.argtypes=[ctypes.c_void_p];flush.restype=ctypes.c_int
    if flush(None):raise OSError('flush')
    print(table(r/'记录/trace.csv.regrasp'))
if __name__=='__main__':
    assert __debug__
    U=Path(sys.argv[1]).resolve();v,tag,op=sys.argv[2:5]
    if op=='prepare':prepare(U,v,tag)
    else:launch(U,v,tag,op)
