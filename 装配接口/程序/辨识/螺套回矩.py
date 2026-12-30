"""Reconstruct the physical moment balance on the actual spin DOF.
The wrist decision is an independent observation at another point.
Replay only the final accepted turn and challenge. Do not extend or score.
"""
from pathlib import Path
import argparse,json,os,csv,shutil,sys,subprocess as sp,math
import numpy as np,mujoco as mj
from 整程 import base,sha,read
here=Path(__file__).resolve().parent
cols=['t','angle_rad','speed_rad_s','fingers','thread','thrust','lock_contact','lock_friction','stop','other','smooth','Ma','J_error','valley_bias','residual']
def one(s,a,b):
    assert s.count(a)==1,a
    return s.replace(a,b)
def build(model,w,end):
    sdk=Path(mj.__file__).resolve().parent;assert mj.__version__=='3.3.7'
    plant=(model/'finish/plant.hpp').read_text()
    cpp=(model/'finish/continuous.cpp').read_text()
    sector='    for(int j=at;j<count;j++){'
    cpp=one(cpp,sector,'''    std::ofstream balance_stream(std::getenv("J35_SPIN"),std::ios::binary);
    balance_stream.exceptions(std::ios::failbit|std::ios::badbit);
'''+sector+f'''
        if(j=={end}) return;
        j35_observe_spin=(j=={end-1})?&balance_stream:nullptr;''')
    plant='#include <fstream>\nstatic thread_local std::ofstream *j35_observe_spin=nullptr;\n'+plant
    # coupling.hpp undefines the local contact-law flag after declaring
    # Inside. Select the observer using the model actually compiled here.
    header=(model/'physics/coupling.hpp').read_text()
    has_valley='struct Valley {'in header
    assert has_valley==('inside.valley.restore(m,d);'in plant)
    assert has_valley==('#define J599_PREFLEX'in header)
    tap='#include "螺套回矩.hpp"'
    if has_valley:tap='#define J35_OBSERVE_VALLEY\n'+tap+'\n#undef J35_OBSERVE_VALLEY'
    plant=one(plant,'        balance();','        balance();\n'+tap)
    (w/'plant.hpp').write_text(plant);(w/'observe.cpp').write_text(cpp)
    lib=w/'probe.so'
    sp.run(['g++','-std=c++17','-march=native','-O3','-fPIC','-shared','-ffp-contract=off',
        '-I'+str(sdk/'include'),'-I'+str(here),*['-I'+str(model/p)for p in ['finish','physics','control']],
        w/'observe.cpp',sdk/'libmujoco.so.3.3.7','-Wl,-rpath,'+str(sdk),'-o',lib],check=True)
    return lib
def mm(path,k):return np.memmap(path,'<f8','r').reshape(-1,k)
def setup(model,r,dest):
    key=r.name;ver=read(dest/'整程'/(key+'.json'));src=read(dest/'撤手条件'/(key+'.json'))
    assert src['model']==ver['model']==sha(model/'model_provenance.json')
    assert src['actual']['result']==ver['receipt']['trial_result']==sha(r/'result.json')
    a=src['actual']['approved'][-1];at=a['turn'];action=at+2
    man=read(r/'manifest.json')
    assert sha(r/'manifest.json')==ver['receipt']['trial_manifest']
    for p,h in read(r/'input.json')['source'].items():assert sha(model/p)==h,p
    assert sha(r/'input.json')==ver['receipt']['current_input']
    for f in ['finish/trajectory.csv.at_'+str(at),'finish/trajectory.csv.sensing','finish/trajectory.csv.guard',
              'finish/trajectory.csv.poses','finish/trajectory.csv.forces','finish/m2_steps.f64',
              'finish/request.json','start/carry.npz','start/live.mjb','start/arm.mjb']:
        assert sha(r/f)==man[f],f
    seq=list(csv.DictReader((r/'finish/trajectory.csv.forces').open()))
    n=lambda e:sum(int(k['steps'])for k in seq if 0<=int(k['index'])<e)
    head,lo,end=map(n,[at,action,action+1])
    assert 0<head<lo<end and head%32==0
    return ver,a,at,action,head,lo,end
def run(model,r,dest,work,recover=False):
    ver,a,at,act,head,lo,end=setup(model,r,dest)
    print(r.name,at,act,head,lo,end,flush=True)
    work.mkdir(parents=True,exist_ok=True);w=work/r.name;f=r/'finish'
    if not recover:
        if shutil.disk_usage(work).free<307*(1<<30):raise OSError('300 GiB reserve')
        w.mkdir()
        lib=build(model,w,act+1)
        env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',J35_WINDOW_THREAD='1',
               J35_SPIN=str(w/'spin.f64'),MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
        for k in ('PYTHONPATH','KCG_ORIGINAL','J35_COMPARE_MOTOR','J35_REPLAY_END'):env.pop(k,None)
        if (r/'orbit.json').exists():env['F_ORBIT_LEDGER']=str(w/'orbit.f64')
        else:env.pop('F_ORBIT_LEDGER',None)
        sp.run([sys.executable,'-Bu',base/'程序/短窗复核.py','--internal',model,r,w,str(at),'4',lib],env=env,cwd=model,check=True)
    assert not read(w/'run.json')['warnings']
    check={}
    for tag,ref,k,step in [('thread.f64','m2_steps.f64',18,1),('trace.csv.guard','trajectory.csv.guard',78,32),
                  ('trace.csv.poses','trajectory.csv.poses',31,1),('trace.csv.sensing','trajectory.csv.sensing',14,32)]:
        ref0=mm(f/ref,k)[head//step:end//step];obs=mm(w/tag,k)
        assert len(ref0)==len(obs)and ref0.tobytes()==obs.tobytes(),(tag,len(ref0),len(obs))
        check[tag]=dict(rows=len(obs),sha=sha(w/tag))
    print('same',end-head,flush=True)
    y=mm(w/'spin.f64',len(cols));n=len(y)
    assert n==end-lo and np.all(np.isfinite(y)),(n,end-lo)
    pos=mm(f/'trajectory.csv.poses',31)
    assert np.max(abs(pos[lo-1:end-1,30]-y[:,1]))<1.e-10
    assert np.max(abs(pos[lo-1:end-1,0]-y[:,0]))<1.e-7
    # Sign and origin of every contribution are those of the same one DOF.
    error=y[:,3:11].sum(1)-y[:,11]
    assert np.max(abs(y[:,12]))<1.e-9
    assert np.max(abs(error-y[:,14]))<1.e-9
    guard=mm(f/'trajectory.csv.guard',78)
    ids=guard[guard[:,1]==act,0].astype(int)
    assert len(ids)>=600 and np.all(np.diff(ids)==32)
    t=mm(f/'m2_steps.f64',18)[lo:end]
    def span(i,j):
        m,n=ids[i]-lo-1,ids[j-1]-lo
        assert 0<=m<n<=len(y)
        block=y[m:n];jj=[*range(3,12)]
        avg={cols[k]:float(block[:,k].mean())for k in jj}
        avg['lock']=avg['lock_contact']+avg['lock_friction']
        return dict(first_step=int(m+lo+1),last_step=int(n+lo),count=int(n-m),time_s=[float(block[0,0]),float(block[-1,0])],
           angle_deg=float(np.rad2deg(block[-1,1]-block[0,1])),
           torque_Nm=avg,peak_abs_moment_residual_Nm=float(abs(error[m:n]).max()),
           stop_max_N=float(t[m:n,10].max()),thread_mean_N=float(t[m:n,9].mean()),seal_mean_N=float(t[m:n,14].mean()))
    out=dest/'回矩分解';out.mkdir(exist_ok=True,parents=True)
    selected=np.arange(ids[576]-lo-1,ids[599]-lo)
    page=out/(r.name+'.csv')
    np.savetxt(page,np.column_stack([lo+selected+1,y[selected],t[selected][:,[9,10,14]]]),delimiter=',',comments='',
       fmt='%.15g',header=','.join(['step',*cols,'thread_N','stop_N','seal_N']))
    note=dict(name=r.name,origin=ver['receipt']['trial_result'],model=ver['model'],station=at,action=act,
       replay_start_step_zero_based=head,verified=check,steps=n,Hz=7680,spin_sha=sha(w/'spin.f64'),control=sha(model/'finish/continuous.cpp'),
       original=sha(model/'finish/plant.hpp'),cpp=sha(here/'螺套回矩.hpp'),program=sha(Path(__file__)),
       observer=sha(w/'observe.cpp'),observer_plant=sha(w/'plant.hpp'),brake_csv=sha(page),
       joint_projection_error_Nm=float(abs(y[:,12]).max()),peak_abs_moment_residual_Nm=float(abs(error).max()),
       drive=span(180,360),brake=span(576,600),
       scope='Mean over simulated physics steps from first to last packet of each window. Pre-step spin sign. Not a wrist estimate or a force limit.')
    path=out/(r.name+'.json')
    path.write_text(json.dumps(note,ensure_ascii=False,allow_nan=False,indent=1)+'\n')
    print(r.name,n,note['peak_abs_moment_residual_Nm'],note['brake'],flush=True)
if __name__=='__main__':
    if not __debug__:raise SystemExit('assertions required')
    a=argparse.ArgumentParser(description=__doc__)
    for k in ('model','trial','evidence','work'):a.add_argument(k,type=Path)
    a.add_argument('--recover',action='store_true');d=a.parse_args()
    run(d.model.resolve(),d.trial.resolve(),d.evidence.resolve(),d.work.resolve(),d.recover)
