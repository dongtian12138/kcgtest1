"""Reproduce the actual L release, then observe up to one minute.
Use an action checkpoint strictly before the first possible seal reversal.
Reference stream digests are measured on the original, unpruned trial.
No decision, feedback, or requested trajectory is altered.
"""
import argparse,csv,hashlib,json,math,os,shutil,subprocess as sp,sys,tempfile
from pathlib import Path
import numpy as np
from 保持复核 import HZ,compile_observer,matrix,measures
from 整程 import sha,read,base
files={'guard':('trajectory.csv.guard','trace.csv.guard',78,32),
       'physical':('m2_steps.f64','thread.f64',18,1),
       'poses':('trajectory.csv.poses','trace.csv.poses',31,1),
       'forces':('2.f64','2.f64',22,1),
       'sensing':('trajectory.csv.sensing','trace.csv.sensing',14,32),
       'bearing':('bearing.f64','bearing.f64',9,1)}
def digest(p,row,rows,width):
    h=hashlib.sha256();n=rows*width*8
    assert n>0 and row>=0 and p.stat().st_size>=(row+rows)*width*8
    with p.open('rb')as f:
        f.seek(row*width*8)
        while n:
            x=f.read(min(n,1<<20));assert x;h.update(x);n-=len(x)
    return h.hexdigest()
def force_bound(live,r,depth,seal):
    # An axial position at the 19.335 mm metal rim bounds all 128 lip
    # coordinates, which have radius below 15 and axial offset 13.2715 mm.
    # A snapshot cannot be used beyond this point unless history is saved.
    law=live/'physics/mate_tables.hpp';assert sha(law)==read(r/'input.json')['source']['physics/mate_tables.hpp']
    with law.open()as stream:
        z=''.join(next(stream)for _ in range(32))
    assert 'lip_a = 13.2715;'in z and 'shoulder = 15.0114;'in z
    assert seal['projection']['stations']==32
    if seal['upper_shoulder_depth_mm']<15.0114-1.e-7:return None
    import mujoco as mj
    from scipy.spatial.transform import Rotation
    m=mj.MjModel.from_binary_path(str(r/'start/live.mjb'));d=mj.MjData(m)
    with np.load(r/'start/carry.npz')as carry:mj.mj_setState(m,d,carry['live'],mj.mjtState.mjSTATE_INTEGRATION)
    mj.mj_kinematics(m,d);axis=d.body('socket').xmat.reshape(3,3)[:,2].copy()
    pose=matrix(r/'finish/trajectory.csv.poses',31)
    for a in range(0,len(pose),16384):
        b=min(a+16384,len(pose));p=pose[a-1:b-1]if a else np.vstack([np.r_[0.,d.qpos],pose[:b-1]])
        X=axis@Rotation.from_quat(p[:,[26,27,28,25]]).as_matrix()
        scalar=depth[a:b,16]
        near=np.flatnonzero((scalar>13.4)&(scalar+19.335*np.hypot(X[:,0],X[:,1])>=15.0114*X[:,2]-1.e-7))
        if len(near):return a+int(near[0])
    return None
def write(path,doc):
    path.parent.mkdir(exist_ok=True,parents=True)
    q=path.with_suffix('.part');q.write_text(json.dumps(doc,ensure_ascii=False,allow_nan=False,indent=1)+'\n');q.replace(path)
def basis(model,r,ev):
    name=r.name;key=name+'.json';f=r/'finish';m=r.with_name(name+'-meter')
    path=ev/'保持起点'/key
    case=read(ev/'整程'/key)
    assert case['hold']['steps']==3*HZ and case['model']==sha(model/'model_provenance.json')
    assert case['receipt']['trial_manifest']==sha(r/'manifest.json') and case['receipt']['trial_result']==sha(r/'result.json')
    if path.is_file():
        written=read(path)
        assert written['name']==name and written['model']==case['model'] and written['input']==sha(r/'input.json')
        assert written['result']==sha(r/'result.json') and written['manifest']==sha(r/'manifest.json')
        return written
    manifest=read(r/'manifest.json')
    for file,h in read(r/'input.json')['source'].items():assert sha(model/file)==h,file
    for file in ['finish/trajectory.csv.forces','finish/request.json','start/live.mjb','start/arm.mjb','start/carry.npz']:
        assert sha(r/file)==manifest[file]
    law=read(model/'model_provenance.json');assert law['prestep_axial']['closing_friction']
    cfg=read(f/'request.json');assert cfg['policy']=='L'and cfg['sub']==4 and cfg['actions'][-1]==[9,3.2]
    with (f/'trajectory.csv.forces').open()as q:actions=[x for x in csv.DictReader(q)if int(x['index'])>=0]
    assert int(actions[-1]['index'])==len(cfg['actions'])-1 and int(actions[-1]['steps'])==24576
    depth=matrix(f/'m2_steps.f64',18)
    seal=read(ev/'端面密封'/key);assert seal['source_result']==case['receipt']['trial_result']
    begin=force_bound(model,r,depth,seal);count=len(depth)
    ids={int(q.name.rsplit('_',1)[-1])for q in f.glob('trajectory.csv.at_*')}
    ok={0:0};head=0
    for row in actions:
        x=int(row['index'])
        if x in ids and (begin is None or head<=begin):ok[x]=head
        head+=int(row['steps'])
    assert head==count
    at=max(ok);start=ok[at];point='finish/trajectory.csv.at_'+str(at) if at else 'start/carry.npz'
    assert sha(r/point)==manifest[point]
    known=read(m/'summary.json')['stages']['finish']['file_sha256'];press=read(ev/'全程止推'/key)
    checks={}
    for label,(orig,target,k,stride)in files.items():
        external=label in ('forces','bearing')
        ref=(m if external else f)/orig
        expected=(known if label=='forces'else press['trace'])if external else manifest['finish/'+orig]
        assert sha(ref)==expected
        off=press['records']-count if label=='bearing'else 0
        n=count//stride;assert ref.stat().st_size==(off+n)*k*8,(label,n,ref.stat().st_size)
        skip=start//stride
        checks[label]=dict(same_rows=n-skip,columns=k,shared=digest(ref,off+skip,n-skip,k),source=expected,
             entire_rows=n,entire=digest(ref,off,n,k)if off else expected)
    doc=dict(name=name,model=case['model'],input=sha(r/'input.json'),result=sha(r/'result.json'),manifest=sha(r/'manifest.json'),
       checkpoint=point,station_sha=manifest[point],station=at,cut_step=start,count=count,first_possible_reverse=begin,
       seal=sha(ev/'端面密封'/key),bearing=sha(ev/'全程止推'/key),streams=checks,program=sha(Path(__file__)))
    write(path,doc)
    print(name,at,start,begin,count,flush=True);return doc
class PrefixMismatch(ValueError):
    pass
def assess_control(status,guards,extra):
    assert extra%32==0 and len(guards)>=extra//32
    flags=guards[-extra//32:,71]
    assert np.isfinite(flags).all()
    alarms=int(np.sum(flags>0));resets=int(np.sum(flags<0))
    ok=(status['code']==0 and status['decision']=='recorded'and not status['warnings']and alarms==0)
    return dict(control_code=int(status['code']),control_decision=status['decision'],late_positive_alarms=alarms,
              late_resets=resets,late_control_ok=ok,extra_packets=len(flags))
def extend(project,model,r,ev,archive,whole=False):
    name=r.name;key=name+'.json';case=read(ev/'整程'/key);setup=read(model/'model_provenance.json')
    b=basis(model,r,ev);at=0 if whole else b['station'];start=0 if whole else b['cut_step']
    ref=r/('finish/trajectory.csv.at_'+str(at)if at else'start/carry.npz')
    assert sha(ref)==read(r/'manifest.json')[str(ref.relative_to(r))]
    for f,h in read(r/'input.json')['source'].items():assert sha(model/f)==h,f
    count=b['count'];dest=ev/'撤手延长';dest.mkdir(exist_ok=True,parents=True)
    archive.mkdir(exist_ok=True,parents=True)
    if shutil.disk_usage(archive).free<301*(1<<30)+(count-start+57*HZ)*1900:raise OSError('300 GiB reserve')
    attempts=ev/'延长复核记录'/key
    with tempfile.TemporaryDirectory(dir=archive)as tmp:
        w=Path(tmp);lib,how=compile_observer(project,model,w)
        env=dict(os.environ,J35_WINDOW_THREAD='1',J35_BEARING_LOG=str(w/'bearing.f64'),OPENBLAS_NUM_THREADS='1',
            OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
        for k in ('PYTHONPATH','KCG_ORIGINAL','J35_COMPARE_MOTOR','J35_REPLAY_END','F_ORBIT_LEDGER'):env.pop(k,None)
        if (r/'orbit.json').exists():env['F_ORBIT_LEDGER']=str(w/'orbit.f64')
        print(name,at,count-start,57*HZ,flush=True)
        proc=sp.run([sys.executable,'-Bu',base/'程序/短窗复核.py','--internal',model,r,w,str(at),'4',lib],env=env,cwd=model)
        status=read(w/'run.json')if (w/'run.json').is_file()else None
        def record_error(reason,**info):
            previous=read(attempts)if attempts.exists()else dict(trial=name,model=case['model'],basis=sha(ev/'保持起点'/key),attempts=[])
            assert previous['basis']==sha(ev/'保持起点'/key)
            previous['attempts'].append(dict(station=at,whole=whole,reason=reason,exit_status=proc.returncode,
               code=status and status.get('code'),decision=status and status.get('decision'),**info))
            write(attempts,previous)
            if at and not whole:raise PrefixMismatch(reason)
            raise RuntimeError((name,reason,info))
        if proc.returncode or status is None:record_error('replay stopped')
        extra=57*HZ;rows={}
        for label,(_,target,k,stride)in files.items():
            check=b['streams'][label];n=check['entire_rows' if whole else 'same_rows']
            h=check['entire'if whole else'shared']
            size=(w/target).stat().st_size if(w/target).exists()else 0
            if size!=(n+extra//stride)*k*8:record_error('stream length',stream=label,bytes=size,expected=(n+extra//stride)*k*8)
            current=digest(w/target,0,n,k)
            if current!=h:record_error('reference mismatch',stream=label,rows=n,expected=h,observed=current)
            rows[label]=dict(same_rows=n,columns=k,shared=h)
        h=matrix(w/'thread.f64',18)[-60*HZ:][:,[9,10,11,12,13,14,16]].copy()
        z=matrix(w/'bearing.f64',9)[-60*HZ:]
        assert np.isfinite(z).all()and len(z)==60*HZ
        raw=matrix(w/'2.f64',22)[-60*HZ:]
        play_delta=np.max(abs(80000.*np.maximum(0.,abs(raw[:,2])-.5)-z[:,3]))
        assert play_delta<1.e-6 and np.max(abs(z[:,0]-raw[:,0]))<1.e-7
        assert np.max(abs(z[:,1]-1./HZ))<1.e-10
        q=matrix(w/'trace.csv.poses',31)[-60*HZ:,30]
        ang=np.rad2deg(q-q[0]);guards=matrix(w/'trace.csv.guard',78)
        windows,quarters=measures(h,ang,setup['metal_pairs'])
        control=assess_control(status,guards,extra)
        p=archive/(name+'.npz');np.savez_compressed(p,last=h.T,phase=ang)
        with np.load(p,allow_pickle=False)as u:assert np.array_equal(u['last'],h.T)and np.array_equal(u['phase'],ang)
        csvpath=dest/(name+'.csv')
        with csvpath.open('w',newline='',encoding='utf-8-sig')as fp:
            wr=csv.DictWriter(fp,list(quarters[0]),lineterminator='\n');wr.writeheader();wr.writerows(quarters)
        rec=dict(name=name,grade=case['grade'],source=case['model'],from_result=b['result'],program=sha(Path(__file__)),
            common=sha(Path(__file__).with_name('保持复核.py')),origin=sha(ev/'保持起点'/key),recorded=rows,
            station=at,station_sha=sha(ref),extended_by_s=57,reference_s=3,rate=HZ,required_pairs=setup['metal_pairs'],
            electrical_configuration=bool(setup['metal_pairs']),observation=how,same_first_3s=True,window=windows,
            quarter_sha=sha(csvpath),retained=sha(p),steps=60*HZ,decision=status['decision'],warnings=status['warnings'],
            rescored=False,bearing_error_N=z[:,4].max(),open_gap_force_N=z[:,5].max(),clear_gap_force_N=z[:,6].max(),
            force_in_clear_gap_steps=int(np.sum(z[:,6]>1.e-5)),play_pressure_max_error_N=play_delta,
            physical_supported=windows[-1]['supported'],combined_supported=bool(windows[-1]['supported']and control['late_control_ok']),
            history_sha=sha(attempts)if attempts.exists()else None,from_start=at==0,**control)
        write(dest/key,rec)
        print(name,case['grade'],windows[-1]['supported'],windows[-1]['low_stop_N'],windows[-1]['bad_steps'],flush=True)
if __name__=='__main__':
    if not __debug__:raise SystemExit('verification requires assertions')
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('project','model','trial','evidence','archive'):p.add_argument(k,type=Path)
    p.add_argument('--basis',action='store_true');p.add_argument('--whole',action='store_true')
    a=p.parse_args()
    if a.basis:basis(a.model.resolve(),a.trial.resolve(),a.evidence.resolve())
    else:
        paths=(a.project.resolve(),a.model.resolve(),a.trial.resolve(),a.evidence.resolve(),a.archive.resolve())
        try:extend(*paths,a.whole)
        except PrefixMismatch as e:
            print('replaying complete finish from original initial state',str(e),flush=True)
            extend(*paths,True)
