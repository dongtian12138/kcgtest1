"""Rebuild a pickup with passive pressure instrumentation and compare
all its original sensor and normal force records, including starts."""
import json,numpy as np,csv,sys,os,shutil,tempfile,subprocess as sp
from pathlib import Path
from 整程 import read,sha
from 止推校正 import once
here=Path(__file__).resolve().parent
columns=['t','pre_z','pre_v','native_z','balance_z','end_z','normal_N','kinematic_um','local_error_N','native_N','balance_N','end_N','open_N','shear_N','iteration_count','max_motion_error_nm']
def change(model,src):
    f='physics/coupling.hpp';old=(model/f).read_text()
    assert 'FreeBearingBalance' in old and old.count('        balance();')==1
    a=once(old,'        balance();','        balance();\n'+(here/'预抓止推.hpp').read_text())
    a=once(a,'        else mj_Euler(m,d);','''        else mj_Euler(m,d);
        int iters=0;for(int i=0;i<std::min(int(mjNISLAND),std::max(1,int(d->nisland)));i++)iters=std::max(iters,d->solver_niter[i]);
        static thread_local std::FILE* proof=std::fopen(std::getenv("J35_PRE_FORCE"),"wb");
        const double end_z=d->qpos[m->nq-2];
        const double vals[]={d->time,x0,vz,p1,pf,end_z,n_sum,k_gap*1000.,local_error,normal(p1),normal(pf),normal(end_z),lift,shear,double(iters),std::abs(end_z-p1)*1.e6};
        if(!proof||std::fwrite(vals,sizeof(vals),1,proof)!=1)throw std::runtime_error("preload witness");
''')
    (src/f).write_text(a)
    return sha(src/f)
def equal(p,q,n):
    assert q.stat().st_size==n and p.stat().st_size>=n,p
    with p.open('rb')as a,q.open('rb')as b:
        while n:
            s=b.read(min(n,1<<20));assert s and s==a.read(len(s)),(p.name,n);n-=len(s)
    return sha(q)
def run(L,model,trial,out,root,recover):
    tag=trial.name;meter=trial.with_name(tag+'-meter');m=read(meter/'registration.json')
    assert m['model']==sha(model/'model_provenance.json')
    R=root/tag;p=R/'sim';r=R/'new';out.mkdir(exist_ok=True,parents=True)
    if not recover:
        if shutil.disk_usage(root.parent).free<305*2**30:raise OSError('300 GiB reserve')
        R.mkdir(parents=True);shutil.copytree(model,p,ignore=shutil.ignore_patterns('bin','__pycache__','*.so','*.pyc'));(p/'bin').mkdir()
        change(model,p)
        for f in (model/'bin').glob('hand-*.bvh'):shutil.copyfile(f,p/'bin'/f.name)
        env=dict(os.environ,J35_PRE_FORCE=str(R/'proof.f64'),J35_LOG=str(R),J35_BEARING_LOG=str(R/'bearing.f64'),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
        for k in ('PYTHONPATH','PYTHONHOME','KCG_ORIGINAL','PYTHONOPTIMIZE'):env.pop(k,None)
        argv=[sys.executable,'-Bu',L/'工具/单次.py',m['case'],'--condition',m['quality'],'--src',p,'--out',r,'--pickup-only']
        if m['lab']=='轨道':argv.append('--orbit')
        with (R/'stdout').open('w')as fp:
            sp.run(argv,cwd=L,env=env,check=True,stdout=fp,stderr=sp.STDOUT)
    A=read(trial/'input.json');B=read(r/'input.json')
    for k,h in A['source'].items():
        if k!='physics/coupling.hpp':assert h==sha(p/k),k
    for k in ('scene','settings','sub','policy'):assert A[k]==B[k],k
    n=read(r/'pickup/prefix.json')['steps'];assert n==read(trial/'pickup/prefix.json')['steps']
    ref=dict(hand=equal(meter/'0.f64',R/'0.f64',176*n),bearing=equal(meter/'bearing.f64',R/'bearing.f64',72*n))
    a=np.memmap(R/'proof.f64','<f8','r').reshape(-1,len(columns))
    t=np.memmap(R/'bearing.f64','<f8','r').reshape(-1,9)
    u=np.memmap(R/'0.f64','<f8','r').reshape(-1,22)
    assert len(a)==n==len(t)==len(u)and np.isfinite(a).all()
    assert np.max(abs(a[:,0]-t[:,0]))<1.e-7 and np.max(abs(a[:,6]-t[:,2]))<1.e-6
    assert np.max(abs(a[:,11]-t[:,3]))<1.e-6
    i=int(t[:,4].argmax())
    with (r/'pickup/history.csv').open()as h:seq=list(csv.DictReader(h))
    phase=next(b['stage']for b in seq if float(b['end_s'])>=t[i,0]-.00001)
    frame=int(np.argmax(np.any(u[:,[7,13,19]]>0.,axis=1)))
    window=np.arange(max(0,i-32),min(len(t),i+33))
    q=out/(tag+'.csv')
    np.savetxt(q,np.column_stack([window,a[window],u[window][:,[19,13,7]]]),delimiter=',',comments='',fmt='%.16g',
       header=','.join(['step_zero']+columns+['F1_N','F2_N','F3_N']))
    rec=dict(name=tag,model=m['model'],script=sha(Path(__file__)),header=sha(here/'预抓止推.hpp'),input=sha(trial/'input.json'),
       observer=sha(p/'physics/coupling.hpp'),proof=sha(R/'proof.f64'),rows=n,bitwise=ref,window=sha(q),step_zero=i,
       phase=phase,max_pressure_error_N=t[i,4],nonzero_air=int(np.count_nonzero(t[:,6])),
       peak_state=dict(zip(columns,map(float,a[i]))),first_touched_step=frame,first_touch_s=u[frame,0],
       peak_fingers_N=u[i,[19,13,7]].tolist(),max_before_step_error_N=a[:,8].max(),maximum_force_balance_N=abs(a[:,10]-a[:,9]).max(),
       max_integration_delta_N=abs(a[:,11]-a[:,10]).max(),root_max_nm=a[:,15].max())
    (out/(tag+'.json')).write_text(json.dumps(rec,allow_nan=False,indent=1,ensure_ascii=False)+'\n')
    print(tag,n,i,phase,rec['peak_state'],rec['first_touch_s'])
if __name__=='__main__':
    if not __debug__:raise SystemExit('enable checks')
    run(*[Path(x).resolve()for x in sys.argv[1:6]],'--recover'in sys.argv)
