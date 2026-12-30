"""Diagnose convergence of a single step on an independent copy of mjData.
By default the complete source pickup must remain bit-identical. Optionally
test propagation from one more accurate step. Never change a recorded score.
"""
from pathlib import Path
import argparse,os,json,csv,sys,shutil,subprocess as sp,numpy as np
from 整程 import sha,read
from 止推校正 import once
here=Path(__file__).resolve().parent
def inject(model,p,step):
    f='physics/coupling.hpp'
    a=(model/f).read_text()
    lo=a.index('    void balance(){')
    hi=a.index('    void balanced_step(){',lo)
    body=a[a.index('{',lo)+1:hi].rstrip()
    assert body.endswith('}')
    body=body[:-1]
    hessian=body[body.index('            mj_fullM('):body.index('            mju_copy(draw.data()')]
    body=once(body,'double remaining=update();','double remaining=update();label("reeval",-1,0,0.);')
    body=once(body,'                if(remaining<prev)break;','                label("newton",j,line,scale);if(remaining<prev)break;')
    body=once(body,'update();break;','update();label("rollback",j,0,0.);break;')
    check=(here/'压差单步.hpp').read_text().replace('@LOOP@',body).replace('@HESSIAN@',hessian)
    check=once(check,'    const int n=m->nv,jz=n-2;','    const int n=m->nv,jz=n-2;const int nv=n;')
    a=a[:hi]+check+a[hi:]
    a=once(a,'        balance();','''        if(std::llround(d->time/m->opt.timestep)==%d){
            mjData* fresh=mj_copyData(nullptr,m,d);
            balance();
            FreeBearingBalance other;other.m=m;other.first=first;other.elastic_start=elastic_start;
            other.check_alternative(fresh,d,std::getenv("J35_PROBE_APPLY")!=nullptr);
            mj_deleteData(fresh);
        }else balance();'''%step)
    (p/f).write_text(a)
    return sha(p/f)
def run(L,model,trial,out,root,step,mode,recover):
    tag=trial.name;key=tag+'_'+str(step)+'_'+mode
    m=read(trial.with_name(tag+'-meter')/'registration.json')
    assert sha(model/'model_provenance.json')==m['model']
    witness=root.parent/'抓前压力'/tag
    q=root/key;p=q/'sim';r=q/'trial'
    if not recover:
        if shutil.disk_usage(root.parent).free<306*2**30:raise OSError('300 GiB reserve')
        q.mkdir(parents=True)
        shutil.copytree(model,p,ignore=shutil.ignore_patterns('bin','*.pyc','__pycache__','*.so'));(p/'bin').mkdir()
        for x in (model/'bin').glob('hand-*.bvh'):shutil.copyfile(x,p/'bin'/x.name)
        inject(model,p,step)
        env=dict(os.environ,J35_POLISH_TRACE=str(q/'step.csv'),J35_LOG=str(q),J35_BEARING_LOG=str(q/'bearing.f64'),
                 OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
        for k in ('PYTHONPATH','PYTHONHOME','KCG_ORIGINAL','PYTHONOPTIMIZE','J35_PROBE_APPLY'):env.pop(k,None)
        if mode=='propagate':env['J35_PROBE_APPLY']='1'
        argv=[sys.executable,'-Bu',L/'工具/单次.py',m['case'],'--condition',m['quality'],'--src',p,'--out',r,'--pickup-only']
        if m['lab']=='轨道':argv.append('--orbit')
        with (q/'log').open('w')as fp:
            sp.run(argv,cwd=L,env=env,check=True,stdout=fp,stderr=sp.STDOUT)
    for k,h in read(trial/'input.json')['source'].items():
        if k!='physics/coupling.hpp':assert sha(p/k)==h,k
    for k in ('scene','settings','sub','policy'):assert read(trial/'input.json')[k]==read(r/'input.json')[k]
    report={}
    for name,width in [('bearing.f64',9),('0.f64',22)]:
        reference=witness/name
        v=np.memmap(reference,'<f8','r').reshape(-1,width)
        u=np.memmap(q/name,'<f8','r').reshape(-1,width)
        end=min(len(v),len(u));n=len(v) if mode=='passive'else step
        assert end>=n and np.isfinite(u).all()and np.array_equal(v[:n],u[:n])
        if mode=='passive':assert sha(q/name)==sha(reference)
        z=dict(before=sha(reference),after=sha(q/name),original=len(v),steps=len(u),prefix=n,bitwise=sha(q/name)==sha(reference))
        if name.startswith('0'):
            z.update(before_peak_N=v[:,[19,13,7]].max(0).tolist(),after_peak_N=u[:,[19,13,7]].max(0).tolist(),
                     max_same_time_force_delta_N=abs(v[:end,[19,13,7]]-u[:end,[19,13,7]]).max(0).tolist(),
                     play_delta_at_target_nm=float(abs(v[step,2]-u[step,2])*1.e6))
        else:
            z.update(before_error_N=float(v[step,4]),after_error_N=float(u[step,4]),after_max_N=float(u[:,4].max()),
                     after_lift_steps=int(np.count_nonzero(u[:,6])))
        report[name]=z
    with (q/'step.csv').open()as f:rows=list(csv.DictReader(f))
    assert rows[-1]['mode']=='selected'
    if mode=='propagate':
        assert sha(out/(tag+'_'+str(step)+'_passive.csv'))==sha(q/'step.csv')
    observed=next(z for z in rows if z['mode']=='production')
    assert abs(float(observed['residual_N'])-report['bearing.f64']['before_error_N'])<1.e-6
    out.mkdir(parents=True,exist_ok=True);shutil.copyfile(q/'step.csv',out/(key+'.csv'))
    result=dict(name=tag,step=step,mode=mode,source=m['model'],input=sha(trial/'input.json'),code=sha(Path(__file__)),
        header=sha(here/'压差单步.hpp'),coupling=sha(p/'physics/coupling.hpp'),witness=sha(q/'step.csv'),streams=report,
        original_residual_N=float(observed['residual_N']),last_residual_N=float(rows[-1]['residual_N']),
        tests=sum(x['mode']=='newton' for x in rows),rollback=any(x['mode']=='rollback' for x in rows),
        altered_steps=int(mode=='propagate'),rescored=False)
    (out/(key+'.json')).write_text(json.dumps(result,indent=1,allow_nan=False,ensure_ascii=False)+'\n')
    print(key,result['tests'],result['rollback'],result['original_residual_N'],result['last_residual_N'],report['0.f64']['after_peak_N'],flush=True)
if __name__=='__main__':
    if not __debug__:raise SystemExit('verification requires assertions')
    p=argparse.ArgumentParser(description=__doc__)
    for label in ['L','model','trial','out','root']:p.add_argument(label,type=Path)
    p.add_argument('step',type=int);p.add_argument('mode',choices=['passive','propagate']);p.add_argument('--recover',action='store_true')
    a=p.parse_args();run(a.L.resolve(),a.model.resolve(),a.trial.resolve(),a.out.resolve(),a.root.resolve(),a.step,a.mode,a.recover)
