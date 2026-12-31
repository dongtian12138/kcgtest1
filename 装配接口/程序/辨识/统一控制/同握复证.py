"""One-factor diagnostic only. Restore the original request for the ordinary
verification grip and validate an unchanged side branch before interpreting
the test. Never resumes into the official score, and never modifies V7 / V8.
"""
from pathlib import Path
import os,shutil,sys,json,ctypes,datetime,csv
from 封版 import ad,read,sha,write
from 续到撤手 import run,table,once
from 重新取证 import resume
from 比对实参 import report
def change(s):
    # The existing traction policy is called on the first verification too.
    # It affects radial commands only. Keep every decision condition as-is.
    return once(s,'tripod::fresh_proof=gap_deferred && verification>=0 &&',
                  'tripod::fresh_proof=verification>=0 &&')
def prepare(U,v,tag):
    e=U/v/'新策略/联试整程';old=(e/'A/模型').resolve();t=e/'整程'/tag
    meta=report/v/'地面/整程'/(tag+'.json')
    a=read(meta);m=read(t/'manifest.json')
    assert not a['mechanical_observation']and not a['passed']
    assert a['grade']=='STOP_UNRESOLVED'and a['events'][-1]['event']=='2'
    assert a['receipt']['trial_manifest']==sha(t/'manifest.json')
    first,second=a['regrasp'][-2:]
    assert first['repeat']==first['release']==second['release']=='0'
    assert first['original']==second['repeat']=='1'and second['valid']=='0'
    at=int(second['turn']);assert at==int(first['turn'])+15
    prior=a['qualification'][-2]
    assert all(prior[k]=='0'for k in ('prior','request_support','stop','retry','reverse_count'))
    assert not any(int(i['reacquire'])for i in a['gap'])
    assert all(sha(t/k)==m[k]for k in ['start/live.mjb','start/arm.mjb','finish/request.json',f'finish/trajectory.csv.at_{at}'])
    assert read(t/'finish/request.json')['actions'][at][0]==6
    area=U/'同握'/v/tag;store=report/v/'同握'/tag
    assert not store.exists() and not area.exists()and shutil.disk_usage(U).free>311*2**30
    store.mkdir(exist_ok=False,parents=True);area.mkdir(exist_ok=False,parents=True)
    spec=read(old.parent/'build.json')
    assert all(sha(old/n)==h for n,h in spec['source'].items())
    pair={}
    for arm in ('replay','traction'):
        root=area/arm;model=root/'模型'
        # No source hardlinks. Only the already-built hand BVH may be read in common.
        shutil.copytree(old,model,ignore=shutil.ignore_patterns('bin','__pycache__','*.pyc','*.log'))
        (model/'bin').mkdir()
        for p in (old/'bin').glob('*.bvh'):(model/'bin'/p.name).symlink_to(p)
        k='finish/continuous.cpp';code=resume((old/k).read_text())
        # Keep both branches within a single regrasp if no clearance is obtained.
        code=once(code,'j==at+51','j==at+6')
        if arm=='traction':code=change(code)
        (model/k).write_text(code)
        b=read(old.parent/'build.json');b['source'][k]=b['changes'][k]=sha(model/k)
        assert all(sha(model/n)==h for n,h in b['source'].items())
        write(root/'build.json',b)
        pair[arm]=dict(build=sha(root/'build.json'),cpp=sha(model/k))
    lock=dict(version=v,tag=tag,station=at,marker=m[f'finish/trajectory.csv.at_{at}'],request=m['finish/request.json'],
        original=sha(meta),manifest=sha(t/'manifest.json'),build=sha(old.parent/'build.json'),program=sha(Path(__file__)),
        paths=pair,from_tray=False,counts_toward_success=False,registered=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        independent_variable='Enable the existing traction plan on every ordinary verification. No gate edits.',
        compare='Byte-exact reproduction of historical failure then compare per-finger peaks, alarm, work, approval and unloading. Never counted in whole runs.')
    write(store/'登记.json',lock)
    print('registered',v,tag,at,pair)
def trial(U,v,tag,arm):
    l=report/v/'同握'/tag/'登记.json';plan=read(l);at=plan['station']
    r=U/'同握'/v/tag/arm;m=r/'模型';t=U/v/'新策略/联试整程/整程'/tag
    assert plan['program']==sha(Path(__file__))and plan['manifest']==sha(t/'manifest.json')
    assert plan['marker']==sha(t/f'finish/trajectory.csv.at_{at}')
    assert plan['paths'][arm]['build']==sha(r/'build.json')
    assert all(sha(m/n)==h for n,h in read(r/'build.json')['source'].items())
    os.chdir(m);run(m,t,r/'记录',at)
    flush=ctypes.CDLL(None).fflush
    flush.argtypes=[ctypes.c_void_p];flush.restype=ctypes.c_int
    if flush(None):raise OSError('flush')
    print(table(r/'记录/trace.csv.regrasp'))
if __name__=='__main__':
    assert __debug__
    u=Path(sys.argv[1]).resolve();v,tag,op=sys.argv[2:5]
    if op=='prepare':prepare(u,v,tag)
    else:trial(u,v,tag,op)
