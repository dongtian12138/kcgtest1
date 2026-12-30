"""Replay the last authorized grip and an independent perturbation.
The second run uses the L axial relief command with the same grip.
Never edit a release flag, simulator force, controller threshold, or grade.
Stop both branches when the open-hand inspection returns its verdict."""
import argparse,json,os,csv,sys,subprocess as sp,shutil
from pathlib import Path
from 螺套回矩 import base,sha,read,cols,np,mj,one,here
def build(model,w):
    sdk=Path(mj.__file__).resolve().parent;assert mj.__version__=='3.3.7'
    plant=(model/'finish/plant.hpp').read_text()
    header=(model/'physics/coupling.hpp').read_text();has_valley='struct Valley {'in header
    assert has_valley==('inside.valley.restore(m,d);'in plant)
    assert has_valley==('#define J599_PREFLEX'in header)
    tap='#include "螺套回矩.hpp"'
    if has_valley:tap='#define J35_OBSERVE_VALLEY\n'+tap+'\n#undef J35_OBSERVE_VALLEY'
    plant='#include <fstream>\nstatic thread_local std::ofstream *j35_observe_spin=nullptr;\n'+plant
    plant=one(plant,'        balance();','        balance();\n'+tap)
    cpp=(model/'finish/continuous.cpp').read_text()
    sector='    for(int j=at;j<count;j++){'
    cpp=one(cpp,sector,'''    std::ofstream balance_stream(std::getenv("J35_SPIN"),std::ios::binary);
    balance_stream.exceptions(std::ios::failbit|std::ios::badbit);
    const bool alter=std::getenv("J35_LESS_SUPPORT")!=nullptr;
'''+sector+'''
        if(j==at+6)return;
        j35_observe_spin=(j==at+2)?&balance_stream:nullptr;''')
    cpp=one(cpp,'const double finish=changed_support?std::min(test.target,reference.ref_f+follow):test.target;',
                 'const double finish=(changed_support||alter)?std::min(test.target,reference.ref_f+follow):test.target;')
    (w/'plant.hpp').write_text(plant);(w/'observe.cpp').write_text(cpp)
    lib=w/'probe.so'
    sp.run(['g++','-std=c++17','-march=native','-O3','-fPIC','-shared','-ffp-contract=off',
        '-I'+str(sdk/'include'),'-I'+str(here),*['-I'+str(model/p)for p in ['finish','physics','control']],
        w/'observe.cpp',sdk/'libmujoco.so.3.3.7','-Wl,-rpath,'+str(sdk),'-o',lib],check=True)
    return lib
def run(model,r,ev,root,mode,recover):
    m=read(r/'manifest.json');src=read(r/'input.json')['source'];j=read(model/'model_provenance.json')
    assert j['prestep_axial']['closing_friction'] and j['registered_L']['policy']=='L'
    for h,digest in src.items():assert sha(model/h)==digest,h
    record=read(ev/'撤手条件'/(r.name+'.json'))
    assert record['actual']['result']==sha(r/'result.json') and record['actual']['manifest']==sha(r/'manifest.json')
    assert record['model']==sha(model/'model_provenance.json')
    at=record['actual']['approved'][-1]['turn']
    assert at>0
    stage=r/'finish'
    for x in ['trajectory.csv.at_'+str(at),'trajectory.csv.forces','trajectory.csv.reserve','trajectory.csv.guard',
              'trajectory.csv.sensing','trajectory.csv.poses','trajectory.csv.qualification','request.json','m2_steps.f64']:
        assert sha(stage/x)==m['finish/'+x]
    with (stage/'trajectory.csv.forces').open()as f:actions=[a for a in csv.DictReader(f)if int(a['index'])>=0]
    def n(step):return sum(int(a['steps'])for a in actions if int(a['index'])<step)
    head=n(at);probe=n(at+2);last=n(at+6);base360=(probe//32+360)*32
    assert 0<head<probe<base360<last
    folder=root/r.name;folder.mkdir(parents=True,exist_ok=True)
    lib=folder/'probe.so'
    if not lib.exists():assert mode=='unchanged';lib=build(model,folder)
    print(r.name,mode,at,head,probe,last,flush=True)
    q=folder/mode
    if not recover:
        if shutil.disk_usage(folder).free<308*2**30:raise OSError('300 GiB reserve')
        q.mkdir()
        env=dict(os.environ,J35_SPIN=str(q/'spin.f64'),J35_WINDOW_THREAD='1',
                 J35_BEARING_LOG=str(q/'bearing.f64'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
        for k in ('PYTHONPATH','PYTHONHOME','KCG_ORIGINAL','J35_COMPARE_MOTOR','J35_REPLAY_END','F_ORBIT_LEDGER','J35_LESS_SUPPORT'):env.pop(k,None)
        if mode=='relief':env['J35_LESS_SUPPORT']='1'
        if (r/'orbit.json').exists():env['F_ORBIT_LEDGER']=str(q/'orbit.f64')
        sp.run([sys.executable,'-Bu',base/'程序/短窗复核.py','--internal',model,r,q,str(at),'4',lib],env=env,cwd=model,check=True)
    status=read(q/'run.json')
    assert not status['warnings'] and status['code']==0 and status['decision']=='recorded'
    meter=r.with_name(r.name+'-meter')
    audit=read(ev/'全程止推'/(r.name+'.json'));log=meter/'bearing.f64'
    assert audit['trace']==sha(log)
    assert sha(meter/'2.f64')==read(meter/'summary.json')['stages']['finish']['file_sha256']
    pre=audit['records']-audit['stages']['finish']['steps']
    streams={};tail=last if mode=='unchanged'else base360
    for k,ref,cols0,stride,offset in [('guard',stage/'trajectory.csv.guard',78,32,0),('sensing',stage/'trajectory.csv.sensing',14,32,0),
        ('poses',stage/'trajectory.csv.poses',31,1,0),('thread.f64',stage/'m2_steps.f64',18,1,0),('bearing.f64',log,9,1,pre),('2.f64',meter/'2.f64',22,1,0)]:
        new=q/(k if k.endswith('.f64')else 'trace.csv.'+k)
        t=np.memmap(new,'<f8','r').reshape(-1,cols0);a=np.memmap(ref,'<f8','r').reshape(-1,cols0)
        start=head//stride;end=tail//stride
        x=a[offset+start:offset+end]
        assert len(t)>=len(x) and t[:len(x)].tobytes()==x.tobytes(),(k,len(t),len(x),np.where(np.any(t[:len(x)]!=x,axis=1))[0][:3])
        if mode=='unchanged':assert len(t)==len(x),(k,len(t),len(x))
        streams[k]=dict(source=sha(ref),actual=sha(new),columns=cols0,shared_rows=len(x),observed=len(t))
    with (q/'trace.csv.qualification').open()as f:votes=list(csv.DictReader(f))
    assert int(votes[-1]['turn'])==at
    if mode=='unchanged':
        with (stage/'trajectory.csv.qualification').open()as f:v=[x for x in csv.DictReader(f)if int(x['turn'])==at]
        assert votes[-1]==v[0]
    out=dict(mode=mode,name=r.name,step0=head,probe0=probe,through=tail,turn=at,vote=votes[-1],status=status['code'],
         source=sha(model/'model_provenance.json'),input=sha(r/'input.json'),result=sha(r/'result.json'),code=sha(Path(__file__)),
         controller=sha(model/'finish/continuous.cpp'),observer=sha(folder/'observe.cpp'),plant=sha(folder/'plant.hpp'),
         station=sha(stage/('trajectory.csv.at_'+str(at))),spin=sha(q/'spin.f64'),streams=streams,rescored=False)
    (q/'audit.json').write_text(json.dumps(out,ensure_ascii=False,allow_nan=False,indent=1)+'\n')
    print('checked',mode,tail-head,votes[-1],flush=True)
if __name__=='__main__':
    if not __debug__:raise SystemExit('requires assertions')
    arg=argparse.ArgumentParser(description=__doc__)
    for z in ['model','trial','evidence','root']:arg.add_argument(z,type=Path)
    arg.add_argument('mode',choices=['unchanged','relief']);arg.add_argument('--recover',action='store_true')
    a=arg.parse_args();run(a.model.resolve(),a.trial.resolve(),a.evidence.resolve(),a.root.resolve(),a.mode,a.recover)
