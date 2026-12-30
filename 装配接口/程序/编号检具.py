"""Compile a native test with bounds assertions and memory instrumentation.
Does not execute the historical fixed-capacity recorder.
"""
from pathlib import Path
import json,csv,hashlib,argparse,os,tempfile,subprocess as sp
import mujoco as mj
src=Path(__file__).resolve();root=src.parents[1];sdk=Path(mj.__file__).resolve().parent
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def run(build,out):
    meta=json.loads((build/'model_provenance.json').read_text());tag=meta['target']
    for rel in ['data/grasp.xml','physics/bars.hpp','physics/contact.hpp','physics/digit_meter.hpp','finish/plant.hpp']:
        assert sha(build/rel)==meta['diff'][rel]['output'],rel
    if meta['source_nq']==30:
        link=meta['kit_bridge']
        assert link['script']==sha(src.parent/'实手/构建.py')
        a,b=link['specializations']['几何编号.py']
        assert a==sha(root/'几何编号.py') and b==meta['geometry_indices']['source']
        assert sha(build/'physics/empty.hpp')==meta['diff']['physics/empty.hpp']['output']
        current=mj.MjModel.from_xml_path(str(build/'data/grasp.xml'))
        shapes=json.loads((build/'data/kit.json').read_text())['shapes']
        fingers={current.geom(j).name for j in range(current.ngeom)if current.geom(j).name[:2]in ('f1','f2','f3')}
        assert fingers==set(shapes),(fingers-set(shapes),set(shapes)-fingers)
    else:
        assert 'geometry_indices'in meta and meta['geometry_indices']['source']==sha(root/'几何编号.py')
    with tempfile.TemporaryDirectory() as t:
        exe=Path(t)/'probe'
        tools=['-fsanitize=address,undefined,bounds','-fno-sanitize-recover=all','-fno-omit-frame-pointer','-D_GLIBCXX_ASSERTIONS']
        sp.run(['g++','-std=c++17','-O1','-g0','-no-pie',*tools,'-I'+str(sdk/'include'),
             *['-I'+str(build/k)for k in ('finish','physics','control')],str(src.with_suffix('.cpp')),
             str(sdk/'libmujoco.so.3.3.7'),'-Wl,-rpath,'+str(sdk),'-o',str(exe)],check=True)
        raw=sp.run([exe,str(build/'data/grasp.xml')],check=True,env={**os.environ,'ASAN_OPTIONS':'abort_on_error=1:detect_leaks=1',
                      'UBSAN_OPTIONS':'halt_on_error=1:print_stacktrace=1'},capture_output=True,text=True)
        if raw.stderr:raise RuntimeError(raw.stderr[:1400])
    values=[int(u)for u in raw.stdout.strip().splitlines()[-1].split()]
    names='geometry meshes record_slots digit_slots wall_cells finger_pieces last_finger key_count last_key initial_contacts'.split()
    assert len(values)==len(names)
    row=dict(zip(names,values))
    assert row['geometry']==row['record_slots']==row['digit_slots']==meta['solver']['ngeom']
    assert row['meshes']==meta['solver']['nmesh'] and row['key_count']==5
    row.update(model=tag,model_sha=sha(build/'model_provenance.json'),flags=tools,library=mj.__version__,
           source=sha(src.with_suffix('.cpp')),classification_sha=sha(build/'physics/bars.hpp'),return_code=raw.returncode)
    out.mkdir(exist_ok=True,parents=True)
    (out/(tag+'.json')).write_text(json.dumps(row,indent=2)+'\n')
    print(tag,values,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('builds',type=Path,nargs='+')
    p.add_argument('--out',type=Path,default=root/'验证/导向/编号')
    a=p.parse_args()
    for b in a.builds:
        try:run(b,a.out)
        except sp.CalledProcessError as e:
            if e.stderr:print(e.stderr[:1000])
            raise
