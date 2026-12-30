"""Replay the last L station. Verify each sample of the recorded motion, then
observe a further 57 s in the same scene. No modification of scores, contacts,
loads, arm commands or software on the registered run path.
"""
import argparse,ast,csv,hashlib,json,os,subprocess as sp,sys,tempfile,shutil
from pathlib import Path
import numpy as np,mujoco as mj
from 整程 import sha,read,base
HZ=7680
def compile_observer(project,model,work):
    # Perform the same isolated edit as the registered 60 s observation.
    original=project/'研究/离手延伸.py'
    tree=ast.parse(original.read_text())
    fn,=[u for u in tree.body if isinstance(u,ast.FunctionDef)and u.name=='change']
    text=(model/'finish/continuous.cpp').read_text()
    assert text==(project/'辨识/控制器/finish/continuous.cpp').read_text()
    needle='        int mode=int(r[0]),N=std::lround(r[1]/dt);'
    extend='        if(j==count-1){if(mode!=9 || N!=24576)throw std::runtime_error("unexpected hold"); N+=57*p.sys.hz;}'
    literals={x.value for x in ast.walk(fn)if isinstance(x,ast.Constant)and isinstance(x.value,str)}
    assert needle in literals and extend in literals and text.count(needle)==1
    src=work/'observe.cpp';lib=work/'observe.so'
    src.write_text(text.replace(needle,needle+'\n'+extend))
    sdk=Path(mj.__file__).resolve().parent
    assert mj.__version__=='3.3.7'
    sp.run(['g++','-std=c++17','-march=native','-fPIC','-shared','-O3','-ffp-contract=off',
       '-I'+str(sdk/'include'),*['-I'+str(model/q)for q in ['finish','physics','control']],
       src,sdk/'libmujoco.so.3.3.7','-Wl,-rpath,'+str(sdk),'-o',lib],check=True)
    return lib,dict(continuation=sha(original),analysis=sha(project/'研究/全组保持.py'),
           original=sha(model/'finish/continuous.cpp'),temporary=sha(src),binary=sha(lib))
def matrix(p,k):
    assert p.stat().st_size%(8*k)==0
    return np.memmap(p,'<f8','r').reshape(-1,k)
def same(ref,other,allow,tags):
    assert len(other)==len(ref)+allow,(tags,len(ref),len(other),allow)
    h=hashlib.sha256()
    for j in range(0,len(ref),8192):
        block=ref[j:j+8192].tobytes()
        assert block==other[j:min(len(ref),j+8192)].tobytes(),(tags,j)
        h.update(block)
    return dict(same_rows=len(ref),columns=ref.shape[1],shared=h.hexdigest())
def measures(cons,angle,required):
    assert required in (0,128)
    assert cons.shape==(60*HZ,7)and angle.shape==(len(cons),)
    assert np.isfinite(cons).all()and np.isfinite(angle).all()
    permit=(np.min(cons[:,:2],axis=1)>0)&(np.max(abs(cons[:,2:4]),axis=1)==0)&(cons[:,4]==required)&(cons[:,5]>0)
    def summary(u,v):
        a,b=int(u*HZ),int(v*HZ)
        w=cons[a:b];z=angle[a:b];off=np.where(~permit[a:b])[0]
        return dict(from_s=u,to_s=v,total=b-a,bad_steps=len(off),supported=not len(off),
            first_bad_s=float((a+off[0])/HZ)if len(off)else None,
            low_thread_N=w[:,0].min(),low_stop_N=w[:,1].min(),high_thread_N=w[:,0].max(),high_stop_N=w[:,1].max(),
            thread_lost=int(sum(w[:,0]<=0)),stop_lost=int(sum(w[:,1]<=0)),seal_low_N=w[:,5].min(),
            touching_steps=int(np.count_nonzero(np.any(w[:,2:4]!=0.,axis=1))),pair_min=w[:,4].min(),
            spin_end_deg=z[-1],range_deg=np.ptp(z),max_abs_deg=np.abs(z).max(),max_abs_um=np.max(np.abs(w[:,6]-cons[0,6]))*1000.)
    times=[(0,3),(3,10),(10,30),(30,60),(3,60),(0,60)]
    rows=[summary(i/4,(i+1)/4)for i in range(240)]
    windows=[summary(*q)for q in times]
    assert sum(x['bad_steps'] for x in rows)==windows[-1]['bad_steps']
    return windows,rows
def run(project,model,trial,evidence,archive):
    result=read(trial/'result.json');f=trial/'finish';meter=trial.with_name(trial.name+'-meter')
    if 'hold'not in result:raise ValueError('No original hold')
    assert result['hold']['steps']==3*HZ
    cfg=read(f/'request.json');official=read(evidence/'整程'/(trial.name+'.json'))
    setup=read(model/'model_provenance.json');assert setup['source_nq']==30
    assert official['model']==sha(model/'model_provenance.json')and official['receipt']['trial_result']==sha(trial/'result.json')
    hashes=read(trial/'manifest.json');assert sha(trial/'manifest.json')==official['receipt']['trial_manifest']
    for name,v in read(trial/'input.json')['source'].items():assert sha(model/name)==v
    assert cfg['policy']=='L'and cfg['sub']==4 and cfg['actions'][-1]==[9,3.2]
    with (f/'trajectory.csv.forces').open()as fp:
        actions=[row for row in csv.DictReader(fp)if int(row['index'])>=0]
    assert int(actions[-1]['index'])==len(cfg['actions'])-1 and int(actions[-1]['steps'])==24576
    points=[int(q.name.rsplit('_',1)[-1])for q in f.glob('trajectory.csv.at_*')]
    at=max(k for k in points if k in {int(q['index'])for q in actions})
    start=sum(int(q['steps'])for q in actions if int(q['index'])<at)
    count=sum(int(q['steps'])for q in actions)
    assert count*144==(f/'m2_steps.f64').stat().st_size and count>=start+24576
    point=f/('trajectory.csv.at_'+str(at));assert sha(point)==hashes['finish/'+point.name]
    for n in ('trajectory.csv.guard','trajectory.csv.poses','m2_steps.f64','trajectory.csv.forces','request.json'):
        assert sha(f/n)==hashes['finish/'+n]
    assert sha(meter/'2.f64')==read(meter/'summary.json')['stages']['finish']['file_sha256']
    case=trial.name;dest=evidence/'撤手延长';dest.mkdir(exist_ok=True,parents=True)
    archive.mkdir(exist_ok=True,parents=True)
    need=(count-start+57*HZ)*1850+2**30
    if shutil.disk_usage(archive).free<300*2**30+need:raise OSError('300 GiB reserve')
    with tempfile.TemporaryDirectory(dir=archive)as t:
        w=Path(t);lib,how=compile_observer(project,model,w)
        env=dict(os.environ,J35_WINDOW_THREAD='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',
           MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
        for k in ('PYTHONPATH','KCG_ORIGINAL','J35_COMPARE_MOTOR','J35_REPLAY_END'):env.pop(k,None)
        if (trial/'orbit.json').exists():env['F_ORBIT_LEDGER']=str(w/'orbit.f64')
        else:env.pop('F_ORBIT_LEDGER',None)
        print(case,at,count-start,57*HZ,flush=True)
        sp.run([sys.executable,'-Bu',base/'程序/短窗复核.py','--internal',model,trial,w,str(at),'4',lib],
            env=env,cwd=model,check=True)
        status=read(w/'run.json');assert not status['warnings']
        tg=matrix(w/'trace.csv.guard',78)
        motion=matrix(w/'trace.csv.poses',31);tr=matrix(w/'thread.f64',18)
        extra=57*HZ
        rows=dict(guard=same(matrix(f/'trajectory.csv.guard',78)[start//32:],tg,extra//32,'guards'),
                  physical=same(matrix(f/'m2_steps.f64',18)[start:],tr,extra,'thread'),
                  poses=same(matrix(f/'trajectory.csv.poses',31)[start:],motion,extra,'poses'),
                  forces=same(matrix(meter/'2.f64',22)[start:],matrix(w/'2.f64',22),extra,'loads'))
        h=tr[-60*HZ:][:,[9,10,11,12,13,14,16]].copy()
        ang=np.rad2deg(motion[-60*HZ:,30]-motion[-60*HZ,30])
        assert np.array_equal(h[:3*HZ],matrix(f/'m2_steps.f64',18)[-3*HZ:][:,[9,10,11,12,13,14,16]])
        windows,quarters=measures(h,ang,setup['metal_pairs'])
        path=archive/(case+'.npz');np.savez_compressed(path,last=h.T,phase=ang)
        with np.load(path,allow_pickle=False)as z:assert np.array_equal(h.T,z['last'])and np.array_equal(ang,z['phase'])
        p=dest/(case+'.csv')
        with p.open('w',newline='',encoding='utf-8-sig')as fp:
            wr=csv.DictWriter(fp,list(quarters[0]),lineterminator='\n');wr.writeheader();wr.writerows(quarters)
        receipt=dict(name=case,grade=official['grade'],from_result=official['receipt']['trial_result'],source=official['model'],
             recorded=rows,program=sha(Path(__file__)),station=at,station_sha=sha(point),extended_by_s=57,
             reference_s=3,rate=HZ,required_pairs=setup['metal_pairs'],electrical_configuration=bool(setup['metal_pairs']),
             observation=how,same_first_3s=True,window=windows,quarter_sha=sha(p),retained=sha(path),
             steps=60*HZ,decision=status['decision'],warnings=status['warnings'],rescored=False,
             late_alarms=int(np.count_nonzero(tg[-extra//32:,71])))
        title=dest/(case+'.json')
        title.with_suffix('.part').write_text(json.dumps(receipt,allow_nan=False,ensure_ascii=False,indent=1)+'\n')
        title.with_suffix('.part').replace(title)
        print(case,official['grade'],windows[-1]['supported'],windows[-1]['low_stop_N'],windows[-1]['bad_steps'],flush=True)
if __name__=='__main__':
    if not __debug__:raise SystemExit('verification requires assertions')
    a=argparse.ArgumentParser(description=__doc__)
    for key in ('project','model','trial','evidence','archive'):a.add_argument(key,type=Path)
    d=a.parse_args();run(*[p.resolve()for p in vars(d).values()])
