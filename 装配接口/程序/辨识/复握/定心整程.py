"""Fresh ground run changing the one axial sampling window of the J599
open-hand camera from the preceding projected-dispersion policy. The
actuator policy, estimator fit, transport planner and route screen are fixed.
"""
from pathlib import Path
import sys,os,subprocess as sp,shutil,json,datetime
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parent))
from 整程 import sha,read,base,setup,write
from 实手整程 import validate
from 实手核验 import validate_trial
from 端面投影 import amend
from 抓前定位 import center_source
key='twin/proof.py'
def run(L,z,tag):
    v,no=tag.split('_L');assert v=='A'
    old=z/'构建'/v/'模型';doc=setup(L,old,v,no)
    assert doc['lab']=='地面'
    baseline=L/'辨识/运行'/doc['lab']/doc['quality']/doc['case']
    d=z/'新策略';reference=d/'静置整程'/v/'模型';src=d/'投影整程'/v/'模型'
    e=d/'定心整程';m=e/v/'模型';root=e/'整程';folder=root/tag;meter=root/(tag+'-meter')
    ev=here.parents[2]/'验证/换抓';store=ev/'定心验证';store.mkdir(exist_ok=True,parents=True)
    if folder.exists()or meter.exists():raise FileExistsError(folder)
    if shutil.disk_usage(src).free<315*2**30:raise OSError('300 GiB floor')
    validate(old,reference,folder,baseline)
    prior=read(src.parent/'build.json')
    assert sha(reference.parent/'build.json')==prior['previous']
    assert all(sha(src/k)==x for k,x in prior['source'].items())
    assert (src/key).read_text()==amend((old/key).read_text())
    tests={a.name:sha(a)for a in (ev/'抓前定位').glob('*.json')};assert len(tests)==7
    for k in tests:
        a=read(ev/'抓前定位'/k);assert a['program']==sha(here/'抓前定位.py')
    if not m.is_dir():
        shutil.copytree(src,m,ignore=shutil.ignore_patterns('bin','__pycache__','*.pyc'))
        (m/key).write_text(center_source((src/key).read_text()))
        b=read(src.parent/'build.json')
        b.update(region=sha(here/'抓前定位.py'),parent_projection=sha(src.parent/'build.json'),open_tests=tests)
        b['changes'][key]=b['source'][key]=sha(m/key)
        write(m.parent/'build.json',b)
    b=read(m.parent/'build.json')
    assert b['source'].keys()==prior['source'].keys()
    assert [f for f,x in b['source'].items()if prior['source'][f]!=x]==[key]
    assert (m/key).read_text()==center_source(amend((old/key).read_text()))
    assert all(sha(m/f)==x for f,x in b['source'].items())
    assert prior['changes']==dict(b['changes'],**{key:sha(src/key)})
    assert b['open_tests']==tests and b['parent_projection']==sha(src.parent/'build.json')
    assert b['region']==sha(here/'抓前定位.py')
    meter.mkdir(parents=True);(meter/'camera').mkdir();file=meter/'registration.json'
    note=dict(case=tag,original_registration=doc,model=sha(m/'model_provenance.json'),changes=b['changes'],
              build=sha(m.parent/'build.json'),controller=sha(m/'finish/continuous.cpp'),evaluator=sha(m/'finish/evaluate.py'),
              handoff_camera=sha(m/'finish/光学接口.py'),work=sha(Path(__file__)),study='regrasp',part_of_registered_L_score=False)
    write(file,note)
    write(store/(tag+'_登记.json'),dict(tag=tag,stamp=datetime.datetime.now(datetime.timezone.utc).isoformat(),only=key,old=sha(src/key),
          new=sha(m/key),open_tests=tests,controller=note['controller'],guard=sha(m/'control/load_guard.hpp'),evaluator=note['evaluator'],
          contact=sha(m/'finish/plant.hpp'),route=sha(m/'challenge/study.py'),camera=sha(m/'twin/sensor.py'),
          build=note['build'],receipt=sha(file),code=note['work'],frozen=True,holdout=False))
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',J35_LOG=str(meter),
        J35_BEARING_LOG=str(meter/'bearing.f64'),J35_CAMERA_LOG=str(meter/'camera'),J35_REPLAY_DISPLAY=str(base.parent/'交付件/校正双环境/回放数据'))
    for k in ('PYTHONPATH','PYTHONHOME','PYTHONOPTIMIZE','KCG_ORIGINAL','J35_COMPARE_MOTOR','J35_REPLAY_END','F_ORBIT_LEDGER','J35_LESS_SUPPORT','J35_SINGLE_TEST'):env.pop(k,None)
    with folder.with_suffix('.log').open('x')as log:
        job=[sys.executable,'-Bu',L/'工具/单次.py',doc['case'],'--condition',doc['quality'],'--src',m,'--out',folder]
        print('fresh',tag,doc['lab'],doc['quality'],doc['case'],note['build'][:14],flush=True)
        sp.run(job,env=env,stdout=log,stderr=sp.STDOUT,cwd=L,check=True)
    audit=validate_trial(L,old,m,folder,baseline)
    print('hand arrays',len(audit['matched_arrays']),flush=True)
if __name__=='__main__':
    assert __debug__;run(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve(),sys.argv[3])
