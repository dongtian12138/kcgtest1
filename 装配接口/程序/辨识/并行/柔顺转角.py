"""A measured load line for the wrist, independent of connector state.
Discard the unexecuted angle so slowing does not become a stored command.
No additional time, force, angle or change to the protective supervisor.
"""
import inspect,sys,os,math,json,shutil,subprocess as sp
from pathlib import Path
import 转动分配 as ref
from 转动分配 import one,sha,read
from 几何 import flags
def turn(cpp):
    cpp=one(cpp,'        double advance=0.,rotation=0.,jam=0.;',
            '        double advance=0.,rotation=0.,jam=0.,previous_ramp=0.,removed=0.;')
    key='                double speed=requested_rate*scale_time;'
    cpp=one(cpp,key,'''                // Use the last delivered sensor packet. Both endpoints
                // already belong to the L squeeze and protective envelopes.
                double fraction=1.;
                if(support && tripod::flat_finish){
                    fraction=std::clamp((tripod::limit-tripod::max3(reg.model.risk))/
                        (tripod::limit-21.4),0.,1.);
                    removed+=(1.-fraction)*std::max(0.,ramp-previous_ramp);
                    previous_ramp=ramp;
                    ramp-=removed;
                }
                double speed=requested_rate*scale_time*fraction;''')
    return cpp
def run(model,r,src,dest):
    import mujoco as mj
    a=read(src.parent/'plan.json');assert a['model']==sha(model/'model_provenance.json')
    assert sha(src.parent/'probe.cpp')==a['patched'] and sha(src.parent/'load_guard.hpp')==a['guard']
    if not(dest/'plan.json').exists():
        dest.mkdir(parents=True)
        for k in ['overlap.o','plant.hpp','parallel.hpp','check.hpp','surface.hpp','station.hpp','crossing.hpp','load_guard.hpp','overlap.cu']:
            shutil.copyfile(src.parent/k,dest/k)
        (dest/'probe.cpp').write_text(turn((src.parent/'probe.cpp').read_text()))
        sdk=Path(mj.__file__).resolve().parent;assert mj.__version__=='3.3.7'
        sp.run(['g++','-std=c++17','-march=native','-fPIC','-shared','-O3','-ffp-contract=off','-I'+str(sdk/'include'),
                *['-I'+str(model/q)for q in ['finish','physics','control']],dest/'probe.cpp',*flags(dest),sdk/'libmujoco.so.3.3.7',
                '-Wl,-rpath,'+str(sdk),'-o',dest/'probe.so'],check=True)
        a.update(lib=sha(dest/'probe.so'),patched=sha(dest/'probe.cpp'),parent=sha(src.parent/'plan.json'),compared=sha(Path(__file__)))
        (dest/'plan.json').write_text(json.dumps(a,indent=1,ensure_ascii=False)+'\n')
    if not(dest/'compliant/run.json').exists():
        text=inspect.getsource(ref.run).replace("'steady'","'compliant'")
        env=dict(vars(ref),__file__=__file__);exec(compile(text,'<compliant-turn>','exec'),env)
        env['run'](model,r,src,dest)
    # The new channel changes the wrist command first. A packet affecting
    # a later sample must have an identical observation history to that point.
    import numpy as np
    from 同起点 import digest,table
    p=dest/'compliant';turn0=a['at']+15
    first=sum(int(x['steps'])for x in table(src/'trace.csv.forces')if int(x['index'])<turn0)
    def y(path):
        v=np.memmap(path/'trace.csv.sensing','<f8','r').reshape(-1,14)
        return v[v[:,1]==turn0]
    x=y(src);b=y(p);n=min(len(x),len(b))
    changed=np.where(np.any(x[:n]!=b[:n],axis=1))[0];assert len(changed) and changed[0]>0
    bound=int(changed[0]);assert b[0,0]==x[0,0]
    paired={}
    for name,w in [('2.f64',22),('thread.f64',18),('trace.csv.poses',31),('bearing.f64',9),('trace.csv.mesh',4),('trace.csv.guard',78),('trace.csv.sensing',14)]:
        stride=32 if w in (14,78)else 1
        u=np.memmap(src/name,'<f8','r').reshape(-1,w)
        v=np.memmap(p/name,'<f8','r').reshape(-1,w)
        i=first if stride==1 else np.where(u[:,1]==turn0)[0].min()
        n=min(len(u)-i,len(v));bad=np.where(np.any(u[i:i+n]!=v[:n],axis=1))[0]
        same=int(bad[0])if len(bad)else n
        assert same>0 and digest(src/name,int(i),same,w)==digest(p/name,0,same,w)
        paired[name]=dict(rows=same,sha=digest(p/name,0,same,w))
    (p/'paired.json').write_text(json.dumps(dict(control_packets=bound,first_packet=b[0,0],streams=paired),indent=1)+'\n')
    print(bound,paired['2.f64']['rows'])
if __name__=='__main__':
    assert __debug__;run(*[Path(v).resolve()for v in sys.argv[1:5]])
