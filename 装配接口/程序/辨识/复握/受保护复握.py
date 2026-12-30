"""Transfer one fixed policy to the unpinned plug with populated sockets.
A forward grip was already scheduled after a refusal. Replay just that
grip, preserving the measured travel, force and protection history.
No release or extra grip may be fabricated from this diagnostic.
"""
from pathlib import Path
import sys,inspect,os,json,shutil,subprocess as sp
import numpy as np,mujoco as mj
here=Path(__file__).resolve().parent;sys.path[:0]=[str(here.parent),str(here.parent/'并行')]
from 转速预算 import revise
import 转动分配 as worker
from 同起点 import table,read,sha,digest
from 几何 import flags,once
def build(model,origin,dest):
    data=read(origin/'plan.json')
    assert data['source']==sha(model/'finish/continuous.cpp')
    for k,n in [('patched','probe.cpp'),('guard','load_guard.hpp'),('device','overlap.o')]:
        assert data[k]==sha(origin/n)
    dest.mkdir(parents=True)
    for name in ['overlap.o','plant.hpp','parallel.hpp','check.hpp','surface.hpp','station.hpp','crossing.hpp','overlap.cu']:
        shutil.copyfile(origin/name,dest/name)
    s=revise((origin/'probe.cpp').read_text(),'soft')
    u=once((origin/'load_guard.hpp').read_text(),'nominal=light+motion*(nominal-light);','nominal=flat_finish?light:light+motion*(nominal-light);')
    (dest/'probe.cpp').write_text(s);(dest/'load_guard.hpp').write_text(u)
    sdk=Path(mj.__file__).resolve().parent
    sp.run(['g++','-std=c++17','-march=native','-fPIC','-shared','-O3','-ffp-contract=off','-I'+str(sdk/'include'),
            *['-I'+str(model/q)for q in ['finish','physics','control']],dest/'probe.cpp',*flags(dest),sdk/'libmujoco.so.3.3.7',
            '-Wl,-rpath,'+str(sdk),'-o',dest/'probe.so'],check=True)
    data.update(parent=sha(origin/'plan.json'),lib=sha(dest/'probe.so'),patched=sha(dest/'probe.cpp'),
        guard=sha(dest/'load_guard.hpp'),compared=sha(Path(__file__)),slope=sha(here.parent/'并行/转速预算.py'))
    (dest/'plan.json').write_text(json.dumps(data,indent=1)+'\n')
def run(z):
    d=z/'新策略';src=d/'未许可复验/B_L05/shoulder5';dest=d/'低载/B_L05'
    model=z/'构建/B/模型';trial=z/'记录/B_L05'
    if not(dest/'plan.json').exists():build(model,src.parent,dest)
    assert sha(dest/'load_guard.hpp')==sha(d/'低载/A_L05/load_guard.hpp')
    file=dest/'steady'
    if not(file/'run.json').exists():
        env=dict(vars(worker),__file__=str(Path(__file__).resolve()))
        exec(compile(inspect.getsource(worker.run),'<one-grasp>','exec'),env)
        env['run'](model,trial,src,dest)
    policy=read(file/'policy.json');pivot=policy['first']
    assert policy['station']==sha(src/f'trace.csv.at_{pivot}') and policy['scored']==False
    start=sum(int(v['steps'])for v in table(src/'trace.csv.forces')if int(v['index'])<pivot)
    results={}
    for k,n in [('thread.f64',18),('2.f64',22),('trace.csv.poses',31),('trace.csv.mesh',4),('bearing.f64',9),('trace.csv.guard',78),('trace.csv.sensing',14)]:
        p,q=[np.memmap(f/k,mode='r',dtype='<f8').reshape(-1,n)for f in (src,file)]
        i=int(np.flatnonzero(p[:,1]==pivot)[0])if n in (14,78)else start
        m=min(len(p)-i,len(q));diff=np.flatnonzero(np.any(p[i:i+m].view('<u8')!=q[:m].view('<u8'),axis=1))
        count=int(diff[0])if len(diff)else m
        assert count>0 and digest(src/k,i,count,n)==digest(file/k,0,count,n)
        results[k]=dict(offset=i,matched=count,sha=digest(file/k,0,count,n))
    original=table(src/'trace.csv.qualification');now=table(file/'trace.csv.qualification')
    assert int(original[-1]['turn'])==pivot and now[-1]['reverse_count']==original[-1]['reverse_count']
    proof=dict(origin=sha(src/'paired.json'),parent=sha(src/'policy.json'),station=policy['station'],
               measured=sha(file/'run.json'),streams=results,prior=original[-1],now=now[-1],score=False)
    (file/'paired.json').write_text(json.dumps(proof,indent=1)+'\n')
    print('matched forward prefix',results['2.f64']['matched'],'steps',now[-1]['current'])
if __name__=='__main__':
    assert __debug__;run(Path(sys.argv[1]).resolve())
