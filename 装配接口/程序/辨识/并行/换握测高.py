"""Additional paired diagnostics with the same sensor/actuator state.
After the short turn do one more existing low-load surface measurement.
The optional lower band changes the regrip target only. Keep all other
commands, gates and treatment of the original vote unchanged.
"""
from pathlib import Path
import os,json,time,sys,inspect,shutil,argparse,subprocess as sp
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
import 换握实验 as parent
from 几何 import prepare,flags
from 换握实验 import sha,read,one,base
pinned_builder=parent.build
def lib_make(model,w):
    opt=prepare(model,w)
    script=inspect.getsource(pinned_builder)
    script=one(script,"(w/'probe.cpp').write_text(cpp)","cpp=adjust(cpp)\n    (w/'probe.cpp').write_text(cpp)")
    script=one(script,"str(w/'probe.cpp'),str(sdk/", "str(w/'probe.cpp'),*flags(w),str(sdk/")
    scope=dict(vars(parent),flags=flags,adjust=adjust)
    exec(compile(script,'<scoped-probe>','exec'),scope)
    return scope['build'](model,w)
def adjust(cpp):
    cpp=one(cpp,'        if(j==at+21)return;','''        if(j==at+21){
            // Inspect after opening even for a positive second vote.
            // Do not proceed if the controller or supervisor stopped.
            if(torqued && !release.passed)throw std::runtime_error("unconfirmed decision");
            torqued=false;release.passed=false;
        }
        if(j==at+28)return;
        if(j==at+6 || j==at+8 || j==at+15 || j==at+21){
            std::cerr<<"timing "<<j<<" "<<std::chrono::duration<double>(
                std::chrono::steady_clock::now().time_since_epoch()).count()<<" elapsed "
                <<std::setprecision(15)<<std::chrono::duration<double>(std::chrono::steady_clock::now()-experiment_clock).count()<<" step "<<step<<std::endl;
        }''')
    cpp=one(cpp,'    const double delta=std::stod','''    const auto experiment_clock=std::chrono::steady_clock::now();
    const double delta=std::stod''')
    cpp=one(cpp,'            if(j==at+8){','            if(j==at+8 || j==at+23){')
    key='                if(mark.phase==2. && reg.off_crown){'
    cpp=one(cpp,key,'''                if(j==at+12 && mark.phase==2. && std::getenv("J35_LOWER_BAND"))
                    mark.chosen=tripod::barrel;
'''+key)
    return cpp
def launcher():
    p=argparse.ArgumentParser(description=__doc__)
    for v in ('model','trial','work'):p.add_argument(v,type=Path)
    p.add_argument('option',choices=['build','repeat','offset','lower','offset_lower'])
    a=p.parse_args()
    model,r,w=a.model.resolve(),a.trial.resolve(),a.work.resolve()
    spec={p.name:sha(p)for p in [Path(__file__),Path(parent.__file__),here/'几何.py',here/'并行接口.hpp',here/'相交.cu']}
    if a.option=='build':
        parent.build=lib_make
        parent.prepare(model,r,w)
        q=read(w/'plan.json')
        q.update(extra=spec,device=sha(w/'overlap.o'),additional='one unloaded registration')
        (w/'plan.json').write_text(json.dumps(q,indent=1,ensure_ascii=False)+'\n')
        return
    q=read(w/'plan.json')
    assert spec==q['extra'] and sha(w/'overlap.o')==q['device'] and sha(w/'probe.so')==q['lib']
    assert sha(model/'model_provenance.json')==q['model'] and sha(model/'finish/continuous.cpp')==q['source']
    assert sha(r/'manifest.json')==q['manifest'] and sha(r/'finish'/('trajectory.csv.at_'+str(q['at'])))==q['station']
    if shutil.disk_usage(w).free<310*2**30:raise OSError('300 GiB reserve')
    f=w/a.option;f.mkdir()
    env=dict(os.environ,J35_OPEN_PHASE_DEG='7.5' if a.option.startswith('offset')else '0',J35_WINDOW_THREAD='1',
             J35_BEARING_LOG=str(f/'bearing.f64'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    for k in ('PYTHONPATH','PYTHONHOME','PYTHONOPTIMIZE','KCG_ORIGINAL','J35_COMPARE_MOTOR','J35_REPLAY_END','F_ORBIT_LEDGER','J35_LESS_SUPPORT','J35_LOWER_BAND'):env.pop(k,None)
    if a.option.endswith('lower'):env['J35_LOWER_BAND']='1'
    t=time.monotonic()
    sp.run([sys.executable,'-Bu',Path(parent.__file__).resolve(),'child',model,r,f,str(q['at']),w/'probe.so'],env=env,cwd=model,check=True)
    status=read(f/'run.json')
    print(r.name,a.option,time.monotonic()-t,status,flush=True)
    assert not status['warnings']
    if status['code'] and status['decision']not in ['guard released','release not verified','insufficient grip reserve','no thread acquisition',
        'rim unconfirmed','transfer inconclusive','arm travel','no handoff','reverse request','changed recovery stroke','insufficient open corridor','unconfirmed decision']:
        raise RuntimeError(status)
if __name__=='__main__':
    if not __debug__:raise SystemExit('requires assertions')
    launcher()
