"""One fresh, closed-loop L-environment trial using the revised control.
No pre-existing trial supplies a state. The original evaluator is immutable.
An unpinned connector can never pass L's 128-pair electrical requirement.
"""
import sys,os,inspect,subprocess as sp,shutil,json,csv
from pathlib import Path
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parent))
from 整程 import sha,read,base,setup,write
def validate(old,m,folder,doc):
    a=read(m.parent/'build.json')
    assert a['baseline']==sha(old/'model_provenance.json')==sha(m/'model_provenance.json')
    for k,v in a['source'].items():assert sha(m/k)==v,k
    for f in old.rglob('*'):
        if not f.is_file()or 'bin'in f.parts or '__pycache__'in f.parts or f.suffix in ('.log','.pyc','.o','.so'):continue
        k=f.relative_to(old).as_posix()
        if not k in a['changes']:assert sha(m/k)==sha(f),k
    assert all(k.startswith('finish/')or k=='control/load_guard.hpp'for k in a['changes'])
    for f in ['finish/evaluate.py','inspection.py','finish/plant.hpp','finish/station.hpp','finish/schedule.py',
            'physics/kit.hpp','physics/rod.hpp','physics/coupling.hpp','physics/mate_tables.hpp','twin/sensor.py']:
        assert sha(m/f)==sha(old/f),f
    if not folder.exists():return
    original=read(doc/'input.json');actual=read(folder/'input.json')
    assert not any(actual[k]for k in ['reuse','branch','from_grasp','parent','entry_only','pickup_only'])
    for k in original:
        if k!='source':assert original[k]==actual[k],k
    for k,v in actual['source'].items():assert sha(m/k)==v,k
    assert read(folder/'harness.json')==read(doc/'harness.json')
    assert read(folder/'wire_contact.json')==read(doc/'wire_contact.json')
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
        validate(old,m,folder,baseline)
        for k in ('J35_LOG','J35_BEARING_LOG','J35_CAMERA_LOG'):env.pop(k,None)
        sp.run([sys.executable,'-Bu','main.py','--verify',folder],cwd=m,env=env,stdout=log,stderr=sp.STDOUT,check=True)
    sp.run([sys.executable,'-Bu',base/'程序/峰值.py',folder],cwd=base,env=env,check=True)
    print('verified through',tag,read(folder/'result.json')['outcome'])
if __name__=='__main__':
    assert __debug__;run(*[Path(x).resolve()for x in sys.argv[1:5]],sys.argv[5])
