"""Transfer the existing flat stored-closure bound across the dwell and
pulse of a re-acquired verification. No retuning, no altered guard trip or
proof. The replay must first match all eight recorded failure streams."""
from pathlib import Path
import sys,os,ctypes,datetime,shutil
from 复握迁移 import guard
from 同握复证 import once,resume,sha,read,write,run,table
from 比对实参 import report
def carry(s):
    return once(s,'verification>=0 && (j==verification || j==verification+2);',
                   'verification>=0 && j>=verification && j<=verification+2;')
def prepare(U,v,tag):
    e=U/v/'新策略/联试整程';old=e/'A/模型';t=e/'整程'/tag
    folder=report/v/'同握'/tag;work=U/'同握'/v/tag;source=report/v/'地面/整程'/(tag+'.json')
    z=read(source);k=z['regrasp'];at=int(k[-1]['turn']);hits=z['events']
    assert not z['passed'] and not z['mechanical_observation']
    assert k[-1]['repeat']=='1'and k[-2]['original']=='1'and k[-2]['repeat']==k[-1]['release']=='0'
    assert int(k[-2]['open'])+10==at and len(hits)==1 and int(hits[0]['index'])==at+2 and int(hits[0]['event'])==2
    assert sum(int(s['reacquire'])for s in z['gap'][:-1])==1
    assert all(z['qualification'][-2][q]=='0'for q in ('prior','request_support','stop','retry','reverse_count'))
    before=read(t/'manifest.json');point=f'finish/trajectory.csv.at_{at}'
    assert sha(t/point)==before[point] and z['receipt']['trial_manifest']==sha(t/'manifest.json')
    assert not work.exists() and not folder.exists() and shutil.disk_usage(U).free>308*2**30
    folder.mkdir(exist_ok=False,parents=True);cases={}
    for arm in ['replay','continuous']:
        d=work/arm;m=d/'模型'
        shutil.copytree(old,m,ignore=shutil.ignore_patterns('bin','__pycache__','*.pyc','*.log'))
        (m/'bin').mkdir()
        for surf in (old/'bin').glob('*.bvh'):(m/'bin'/surf.name).symlink_to(surf)
        b=read(old.parent/'build.json');assert all(sha(m/n)==h for n,h in b['source'].items())
        cpp='finish/continuous.cpp';h='control/load_guard.hpp'
        s=once(resume((m/cpp).read_text()),'j==at+51','j==at+6')
        s=once(s,'        verification=at;','        verification=at;gap_deferred=true;')
        if arm=='continuous':
            s=carry(s);(m/h).write_text(guard((m/h).read_text()))
        (m/cpp).write_text(s)
        for n in [cpp,h]:b['source'][n]=b['changes'][n]=sha(m/n)
        write(d/'build.json',b);cases[arm]=dict(build=sha(d/'build.json'),cpp=sha(m/cpp),guard=sha(m/h))
    note=dict(program=sha(Path(__file__)),version=v,tag=tag,station=at,paths=cases,marker=before[point],
        original=sha(source),manifest=sha(t/'manifest.json'),from_tray=False,counts_toward_success=False,
        objective='Unchanged main rotation. Bound stored flexion through dwell and verification at the same threshold. Confirm original suffix and first command divergence first.',
        registered=datetime.datetime.now(datetime.timezone.utc).isoformat())
    write(folder/'登记.json',note);print('locked regrip',at)
def start(U,v,tag,arm):
    d=U/'同握'/v/tag/arm;m=d/'模型';p=U/v/'新策略/联试整程/整程'/tag
    lock=read(report/v/'同握'/tag/'登记.json')
    assert lock['program']==sha(Path(__file__))and lock['paths'][arm]['build']==sha(d/'build.json')
    assert lock['manifest']==sha(p/'manifest.json')and lock['marker']==sha(p/('finish/trajectory.csv.at_'+str(lock['station'])))
    assert all(sha(m/n)==z for n,z in read(d/'build.json')['source'].items())
    os.chdir(m);run(m,p,d/'记录',lock['station'])
    flush=ctypes.CDLL(None).fflush;flush.argtypes=[ctypes.c_void_p];flush.restype=ctypes.c_int
    if flush(None):raise OSError('native flush')
    print(table(d/'记录/trace.csv.regrasp'))
if __name__=='__main__':
    assert __debug__;u=Path(sys.argv[1]).resolve();v,t,cmd=sys.argv[2:5]
    if cmd=='prepare':prepare(u,v,t)
    else:start(u,v,t,cmd)
