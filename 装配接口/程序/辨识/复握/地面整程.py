"""Fresh ground run. Use 实手核验.py for the independent native verifier,
followed by 整程存证.py. The original first-run launcher is retained for
reproducibility of its exact request receipt, including the failed assertion.
"""
from pathlib import Path
import sys,os,subprocess as sp,shutil
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parent))
from 整程 import sha,read,base,setup,write
from 实手整程 import validate
from 实手核验 import validate_trial
def run(L,old,m,root,tag):
    v,no=tag.split('_L');doc=setup(L,old,v,no)
    assert doc['lab']=='地面' and not root.is_relative_to(L)and not root.is_relative_to(m)
    baseline=L/'辨识/运行'/doc['lab']/doc['quality']/doc['case']
    folder=root/tag;meter=root/(tag+'-meter')
    validate(old,m,folder,baseline)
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
    # A model replacement changes the hash of the whole scene archive.
    # Validate at the component level in addition to the build hash.
    check_build=validate_trial(L,old,m,folder,baseline)
    print("independent hand arrays",len(check_build['matched_arrays']),flush=True)
if __name__=='__main__':
    assert __debug__;run(*[Path(x).resolve()for x in sys.argv[1:5]],sys.argv[5])
