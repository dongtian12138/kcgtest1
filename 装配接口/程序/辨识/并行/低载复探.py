"""A controlled test on the A regrasp. Remove the proof-stage squeeze
increase. The planned proof angle, measured load test and all alarms stay
as registered. No release is inferred from the actuator command."""
import inspect,sys,os,shutil,time,subprocess as sp,json
from pathlib import Path
import 柔顺转角 as ref
from 几何 import once,flags
from 同起点 import table,digest,read,sha
def build(model,src,dest):
    import mujoco as mj
    m=read(src.parent/'plan.json')
    assert m['lib']==sha(src.parent/'probe.so') and m['model']==sha(model/'model_provenance.json')
    assert m['guard']==sha(src.parent/'load_guard.hpp')and m['patched']==sha(src.parent/'probe.cpp')
    dest.mkdir(parents=True)
    for k in ['overlap.o','plant.hpp','parallel.hpp','check.hpp','surface.hpp','station.hpp','crossing.hpp','probe.cpp','overlap.cu']:
        shutil.copyfile(src.parent/k,dest/k)
    guard=once((src.parent/'load_guard.hpp').read_text(),
        'nominal=light+motion*(nominal-light);',
        'nominal=flat_finish?light:light+motion*(nominal-light);')
    (dest/'load_guard.hpp').write_text(guard)
    sdk=Path(mj.__file__).resolve().parent;assert mj.__version__=='3.3.7'
    sp.run(['g++','-std=c++17','-march=native','-fPIC','-shared','-O3','-ffp-contract=off','-I'+str(sdk/'include'),
        *['-I'+str(model/u)for u in ['finish','physics','control']],dest/'probe.cpp',*flags(dest),sdk/'libmujoco.so.3.3.7',
        '-Wl,-rpath,'+str(sdk),'-o',dest/'probe.so'],check=True)
    m.update(guard=sha(dest/'load_guard.hpp'),source_soft=sha(src.parent/'plan.json'),parent=sha(src.parent/'plan.json'),lib=sha(dest/'probe.so'),compared=sha(Path(__file__)))
    (dest/'plan.json').write_text(json.dumps(m,indent=1,ensure_ascii=False)+'\n')
def check(src,dst):
    name='light'
    base=read(src/'policy.json');k=base['first'];branch=dst/name;new=read(branch/'policy.json')
    assert base['station']==new['station']
    rows=table(src/'trace.csv.forces')
    n=sum(int(r['steps'])for r in rows if int(r['index'])<k+2)
    audit={}
    for f,w,stride in [('thread.f64',18,1),('trace.csv.poses',31,1),('trace.csv.mesh',4,1),('bearing.f64',9,1),('2.f64',22,1),('trace.csv.sensing',14,32),('trace.csv.guard',78,32)]:
        assert digest(src/f,0,n//stride,w)==digest(branch/f,0,n//stride,w),f
        audit[f]=digest(src/f,0,n//stride,w)
    (branch/'paired.json').write_text(json.dumps(dict(steps=n,streams=audit,control=sha(src/'policy.json'),alternative=sha(branch/'policy.json')),indent=1)+'\n')
    print('same turning stroke and dwell',n)
if __name__=='__main__':
    assert __debug__;m,r,src,dest=[Path(k).resolve()for k in sys.argv[1:5]]
    if not(dest/'plan.json').exists():build(m,src,dest)
    if not(dest/'light/run.json').exists():
        q=inspect.getsource(ref.ref.run).replace("'steady'","'light'")
        env=dict(vars(ref.ref),__file__=__file__);exec(compile(q,'<light-probe>','exec'),env)
        env['run'](m,r,src,dest)
    check(src,dest)
