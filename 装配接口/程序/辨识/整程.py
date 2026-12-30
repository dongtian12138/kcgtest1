"""Launch one registered L trial with only the connector and its interface changed.
The official harness, the two environments, noise presets and controller come
directly from the registered L project. Each run starts at the tray.
"""
import os,sys,subprocess as sp,hashlib,shutil,json,csv,argparse,contextlib
from pathlib import Path
base=Path(__file__).resolve().parents[2]
def read(p):return json.loads(p.read_text())
def sha(p):
    with p.open('rb')as fp:return hashlib.file_digest(fp,'sha256').hexdigest()
def setup(L,model,variant,number):
    # Execute the same read-only provenance checks as the registered driver.
    sys.path.insert(0,str(L/'辨识'))
    import 运行 as registered
    source=registered.setup()
    assert source.resolve()==(L/'辨识/控制器').resolve()
    with (L/'结果/逐次核验摘要.csv').open(encoding='utf-8-sig')as fp:
        lab,quality,key=next(row[1:4]for row in csv.reader(fp)if row[0]==number)
    assert [lab,quality,key]in read(L/'辨识/登记.json')['项目']
    meta=read(model/'model_provenance.json')
    assert meta['target']==variant and meta['source_nq']==30
    assert meta['metal_pairs']==(128 if variant in ('C','TE')else 0)
    assert all(s in meta for s in ('tail_contact','force_balance','mount_geometry','kit_bridge'))
    assert 'refined_digits' not in meta and 'rib_intersection'not in meta
    original=registered.names(source);current=registered.names(model)
    diff=[k for k in original if current[k]!=original[k]]
    assert all(k in meta['diff']and meta['diff'][k]['output']==current[k]for k in diff)
    assert all(not k.startswith(('control/','branch/','challenge/')) for k in diff)
    for f in ('finish/continuous.cpp','finish/evaluate.py','control/load_guard.hpp','physics/orbit.hpp','data/kit.json',
              'physics/kit.hpp','physics/kit_constants.hpp','physics/pressure.hpp','physics/root_bridge.hpp','main.py','twin/sensor.py'):
        assert original[f]==current[f],f
    # The existing rod equations are unchanged. Only mount position changes.
    u=(source/'physics/rod.hpp').read_text();v=(model/'physics/rod.hpp').read_text()
    length=meta['mount_geometry']['lever_mm']
    assert u.replace('tip_z=.0310134;',f'tip_z={length:.6f}e-3;')==v
    rec=read(L/'辨识/源码.json')
    info=dict(code=number,variant=variant,lab=lab,quality=quality,case=key,registration=sha(L/'辨识/登记.json'),
              reference=sha(L/'辨识/源码.json'),launcher=sha(L/'工具/单次.py'),controller=original['control/load_guard.hpp'],
              sequence=original['finish/continuous.cpp'],evaluator=original['finish/evaluate.py'],original_files=len(original),different=diff,
              original_paths=sorted(k for k in original if k not in diff),model=sha(model/'model_provenance.json'),
              connectors=meta['metal_pairs'],rod_mount_mm=length,from_tray=True)
    return info
def write(p,d):
    with p.open('x')as fp:fp.write(json.dumps(d,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
def compare_input(L,m,t,doc):
    ref=L/'辨识/运行'/doc['lab']/doc['quality']/doc['case']
    prev=read(ref/'input.json');now=read(t/'input.json')
    assert not now['reuse'] and not now['branch'] and not now['from_grasp'] and not now['parent']
    assert now['policy']=='L' and not now['entry_only'] and not now['pickup_only']and now['sub']==4
    for k in set(prev)|set(now):
        if k!='source':assert prev[k]==now[k],(k,prev[k],now[k])
    assert all(sha(m/k)==h for k,h in now['source'].items())
    for k in ('control/load_guard.hpp','finish/continuous.cpp','finish/evaluate.py','physics/orbit.hpp'):
        assert prev['source'][k]==now['source'][k]
    assert read(t/'harness.json')==read(ref/'harness.json')
    h=read(t/'harness.json');assert h['nodes']==33 and h['core_count']==32 and h['bridge_hz']==1000 and h['kit_order']==[3,2,1]
    env=doc['lab'];assert ('iss_'in now['scene']['mode'])==(env=='轨道')
    return dict(tag=t.name,original_input=sha(ref/'input.json'),current_input=sha(t/'input.json'),harness=sha(t/'harness.json'),
        registered_harness=sha(ref/'harness.json'),matching_scene=True,matching_settings=True,matching_harness=True,
        original_result=sha(ref/'result.json'),model=doc['model'],fields=now['scene'],original_hz=[1920,7680],frame_rate=240)
def start(L,model,place,variant,number):
    note=setup(L,model,variant,number)
    assert not place.is_relative_to(L)and not place.is_relative_to(model)and not place.is_relative_to(base)
    lab,quality,key=[note[x]for x in ('lab','quality','case')]
    folder=place/(variant+'_L'+number);met=place/(folder.name+'-meter')
    assert not folder.exists()and not met.exists()
    place.mkdir(exist_ok=True,parents=True)
    if shutil.disk_usage(place).free<307*2**30:raise OSError('disk reserve')
    met.mkdir()
    write(met/'registration.json',note)
    env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','J35_LOG':str(met)}
    for k in ('PYTHONPATH','PYTHONHOME','PYTHONOPTIMIZE'):env.pop(k,None)
    env.pop('J35_BEARING_LOG',None)
    if read(model/'model_provenance.json').get('axial_bearing',{}).get('resolve'):
        env['J35_BEARING_LOG']=str(met/'bearing.f64')
    launch=[sys.executable,'-Bu',str(L/'工具/单次.py'),key,'--condition',quality,'--src',str(model),'--out',str(folder)]
    if lab=='轨道':launch.append('--orbit')
    print(folder.name,lab,quality,key,'L',note['controller'][:12],'32x550',flush=True)
    with folder.with_suffix('.log').open('x')as log:
        sp.run(launch,cwd=L,env=env,stdout=log,stderr=sp.STDOUT,check=True)
        env.pop('J35_LOG',None);env.pop('J35_BEARING_LOG',None)
        sp.run([sys.executable,'-Bu','main.py','--verify',str(folder)],cwd=model,env=env,stdout=log,stderr=sp.STDOUT,check=True)
    receipt=compare_input(L,model,folder,note)
    write(met/'paired.json',receipt)
    sp.run([sys.executable,'-Bu',str(base/'程序/峰值.py'),str(folder)],cwd=base,env=env,check=True)
    print('VERIFIED',folder.name,read(folder/'result.json')['outcome'],flush=True)
if __name__=='__main__':
    if not __debug__:raise SystemExit('use assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path);p.add_argument('model',type=Path);p.add_argument('runs',type=Path)
    p.add_argument('variant',choices=('C','TE','A','B'));p.add_argument('case',type=int,choices=range(1,33));p.add_argument('--check',action='store_true')
    a=p.parse_args();L=a.source.resolve(strict=True);b=a.model.resolve(strict=True);key=f'{a.case:02d}'
    if a.check:print(setup(L,b,a.variant,key)['different'])
    else:start(L,b,a.runs.resolve(),a.variant,key)
