"""One prospective ground assembly with tilt-corrected dispersion.
No new sensor, hidden state, sequence, dynamics, force threshold or grading.
The predecessor and proposed controller are independently bound to output.
"""
from pathlib import Path
import sys,os,json,shutil,subprocess as sp,datetime
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parent))
from 整程 import sha,read,base,setup,write
from 实手整程 import validate
from 实手核验 import validate_trial
from 端面投影 import amend
key='twin/proof.py'
def verify_sources(old,ref,m,ev):
    prior=read(ref.parent/'build.json');q=read(m.parent/'build.json')
    assert q['previous']==sha(ref.parent/'build.json')and q['projection']==sha(here/'端面投影.py')
    assert prior['source'].keys()==q['source'].keys()
    assert [k for k,x in prior['source'].items()if q['source'][k]!=x]==[key]
    assert (m/key).read_text()==amend((old/key).read_text())
    assert (old/key).read_bytes()==(ref/key).read_bytes()
    for k,x in q['source'].items():assert sha(m/k)==x
    for k,x in q['tests'].items():assert sha(ev/'投影检查'/k)==x
    assert key not in prior['changes']and q['changes']==dict(prior['changes'],**{key:sha(m/key)})
def build(old,m,tag):
    ev=here.parents[2]/'验证/换抓';v=tag.split('_')[0]
    ref=m.parents[2]/'静置整程'/v/'模型'
    assert old.name=='模型'and m.name=='模型'and m.parents[1].name=='投影整程'
    a=read(ref.parent/'build.json');tests={}
    for f in (ev/'投影检查').glob('*.json'):
        x=read(f)
        assert len(x['negative'])==10 and not any(i['outcome']=='CONSISTENT' for i in x['negative'])
        assert x['original_encoder'] and x['proposed']['reason']=='CONSISTENT'
        assert x['generator']==sha(here/'端面投影.py')
        tests[f.name]=sha(f)
    assert len(tests)==7 and not m.exists()
    for k,r in a['source'].items():assert sha(ref/k)==r
    assert sha(old/key)==a['source'][key]
    shutil.copytree(ref,m,ignore=shutil.ignore_patterns('bin','__pycache__','*.pyc'))
    (m/key).write_text(amend((ref/key).read_text()))
    a.update(previous=sha(ref.parent/'build.json'),projection=sha(here/'端面投影.py'),tests=tests)
    a['source'][key]=a['changes'][key]=sha(m/key)
    write(m.parent/'build.json',a)
    o=ev/'投影验证';o.mkdir(exist_ok=True,parents=True)
    reg=dict(tag=tag,task='same input following a rejected ground pickup',stamp=datetime.datetime.now(datetime.timezone.utc).isoformat(),
             previous=a['previous'],current=sha(m.parent/'build.json'),code=sha(Path(__file__)),tests=tests,
             only=key,old=sha(ref/key),new=sha(m/key),controller=sha(m/'finish/continuous.cpp'),guard=sha(m/'control/load_guard.hpp'),
             evaluator=sha(m/'finish/evaluate.py'),plant=sha(m/'finish/plant.hpp'),holdout=False,
             original_failure=sha(ev/'静置验证/地面/整程'/(tag+'.json')))
    with (o/(tag+'_登记.json')).open('x')as f:json.dump(reg,f,ensure_ascii=False,indent=1);f.write('\n')
    return ref,ev
def run(L,old,m,root,tag):
    v,no=tag.split('_L');doc=setup(L,old,v,no)
    assert doc['lab']=='地面' and not root.is_relative_to(L)and not root.is_relative_to(m)
    baseline=L/'辨识/运行'/doc['lab']/doc['quality']/doc['case']
    folder=root/tag;meter=root/(tag+'-meter')
    ref,ev=build(old,m,tag)
    validate(old,ref,folder,baseline)
    verify_sources(old,ref,m,ev)

    if folder.exists()or meter.exists():raise FileExistsError(folder)
    if shutil.disk_usage(m).free<312*2**30:raise OSError('300 GiB floor')
    meter.mkdir(parents=True);(meter/'camera').mkdir()
    note=dict(case=tag,original_registration=doc,model=sha(m/'model_provenance.json'),changes=read(m.parent/'build.json')['changes'],
              build=sha(m.parent/'build.json'),controller=sha(m/'finish/continuous.cpp'),evaluator=sha(m/'finish/evaluate.py'),
              handoff_camera=sha(m/'finish/光学接口.py'),work=sha(Path(__file__)),study='regrasp',part_of_registered_L_score=False)
    write(meter/'registration.json',note)
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',J35_LOG=str(meter),
        J35_BEARING_LOG=str(meter/'bearing.f64'),J35_CAMERA_LOG=str(meter/'camera'),J35_REPLAY_DISPLAY=str(base.parent/'交付件/校正双环境/回放数据'))
    for k in ('PYTHONPATH','PYTHONHOME','PYTHONOPTIMIZE','KCG_ORIGINAL','J35_COMPARE_MOTOR','J35_REPLAY_END','F_ORBIT_LEDGER','J35_LESS_SUPPORT','J35_SINGLE_TEST'):env.pop(k,None)
    with folder.with_suffix('.log').open('x')as log:
        job=[sys.executable,'-Bu',L/'工具/单次.py',doc['case'],'--condition',doc['quality'],'--src',m,'--out',folder]
        print('fresh',tag,doc['lab'],doc['quality'],doc['case'],flush=True)
        sp.run(job,env=env,stdout=log,stderr=sp.STDOUT,cwd=L,check=True)
    verify_sources(old,ref,m,ev)
    # A model replacement changes the hash of the whole scene archive.
    # Validate at the component level in addition to the build hash.
    check_build=validate_trial(L,old,m,folder,baseline)
    print("independent hand arrays",len(check_build['matched_arrays']),flush=True)
if __name__=='__main__':
    assert __debug__;run(*[Path(x).resolve()for x in sys.argv[1:5]],sys.argv[5])
