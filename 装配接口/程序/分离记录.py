"""Inspect the deep-search episode independently of the controller score.
A missing episode means the ordinary lookup stayed active at all times.
"""
from 分离验证 import fcl_probe,objects,digest,read,Path,np,root,json,csv,argparse
import hashlib
def fmap(p,k):
    assert p.stat().st_size%(k*8)==0,p
    return np.memmap(p,'<f8','r').reshape(-1,k)
def prefix(a,b):
    result={}
    for f in ('0.f64','1.f64','2.f64','m2_steps.f64','pressure.f64'):
        k=a/f;h=b/f;size=k.stat().st_size
        assert size<=h.stat().st_size
        with h.open('rb')as fp:
            sig=hashlib.sha256()
            while size>0:
                chunk=fp.read(min(2**20,size));assert chunk;size-=len(chunk);sig.update(chunk)
        assert sig.hexdigest()==digest(k),(a,b,f)
        result[f]=sig.hexdigest()
    return result
def meter(f):return f.with_name(f.name+"-meter")

import mujoco as mj
def compare(reference,trial):
    src=read(reference/'input.json');trace=read(trial/'input.json')
    assert src['scene']==trace['scene']and src['sub']==trace['sub']
    delta=sorted(n for n in set(src['source'])|set(trace['source'])if src['source'].get(n)!=trace['source'].get(n))
    assert delta==['finish/plant.hpp','finish/station.hpp'],delta
    before,after=meter(reference),meter(trial)
    old=read(before/'summary.json');new=read(after/'summary.json')
    assert not any(trace[k]for k in ('parent','from_grasp','branch','reuse','entry_only','pickup_only'))
    for k in ('transfer','entry'):
        assert old['stages'][k]['file_sha256']==new['stages'][k]['file_sha256']
    with np.load(reference/'start/carry.npz')as a,np.load(trial/'start/carry.npz')as b:
        assert set(a.files)==set(b.files)and all(np.array_equal(a[k],b[k])for k in a.files)
    return dict(unchanged_physical_checkpoint=True,changed_source=delta,primary_status=old['outcome'],
        primary_result=old['evidence_sha'],identical_prefix=prefix(before,after))
def verify(build,trial,out,reference=None,partial=False):
    meta=read(build/'model_provenance.json');params=meta['separation']
    if 'work'in params:
        assert digest(root/'模型/局部分离.hpp')==params['algorithm']
        assert digest(root/'模型/分离接口.hpp')==params['interface']
        assert digest(root/'模型/力矩投影.hpp')==params['work']
        width=33
    else:
        # Archived pre-release diagnostic. The original constant-width
        # instrumentation recorded the arm residual but not its correction.
        assert params['algorithm']=='15d8aabddfea65ac737796507942fbaec1f3ceaf4f93ea65d989b985e5b17cfa'
        width=32
    assert digest(build/'finish/plant.hpp')==meta['diff']['finish/plant.hpp']['output']
    folder=meter(trial);log=folder/'separation.f64'
    if meta['source_nq']==30:
        assert read(trial/'input.json')['policy']=='L'
        thread_trace=trial/'finish/m2_steps.f64'
    else:
        assert meta['source_nq']==24
        thread_trace=folder/'m2_steps.f64'
    if not log.is_file():
        assert not partial
        u=read(folder/'summary.json')
        if 'finish'in u['stages']:
            w=fmap(thread_trace,18)
            assert min(w[:,17])>=-.020
        record=dict(trial=trial.name,activated=False,steps=0,source=params,result=u['evidence_sha'],outcome=u['outcome'])
        if out:
            out.mkdir(exist_ok=True,parents=True)
            (out/(trial.name+'.json')).write_text(json.dumps(record,indent=2)+'\n')
        return record
    if partial:
        count=log.stat().st_size//(8*width)
        t=np.array(np.memmap(log,'<f8','r',shape=(count,width)))
        def view(path,k):return np.memmap(path,'<f8','r',shape=(path.stat().st_size//(8*k),k))
    else:t=fmap(log,width);view=fmap
    assert np.isfinite(t).all()
    body=view(trial/'finish/trajectory.csv.poses',1+meta['source_nq'])
    f=view(folder/'2.f64',22);m=view(thread_trace,18)
    if partial:t=t[t[:,0]<=f[min(len(f),len(m),len(body))-3,0]]
    else:assert len(f)==len(m)==len(body)
    idx=np.searchsorted(f[:,0],t[:,0])
    assert idx[0]>0 and np.array_equal(f[idx,0],t[:,0])and np.all(np.diff(idx)>=0)
    assert np.array_equal(m[idx,17],t[:,12])
    assert np.all(t[:,7]<1.e-6) and np.all(t[:,8]<1.e-6)and np.all(t[:,13]<.080)
    assert t[:,9].max()<=2*np.sin(np.pi/24.) and t[:,10].max()<=7.62/6.
    over=np.where(m[:idx[-1]+1 if partial else len(m),17]<-.020)[0]
    assert not len(np.setdiff1d(over,idx[t[:,13]>.02]))
    ids=t[:,1]*3+t[:,2]
    assert np.all(ids==np.floor(ids)) and ids.max()<9 and ids.min()>=0
    # For the same pair of helical starts the change in the distance
    # to non-overlap is bounded by rigid-body displacement.
    binary=build/'finish/socket.bin'
    assert digest(binary)==meta['thread']['out_sha']
    with binary.open('rb')as fp:
        n=int(np.fromfile(fp,'<i4',2)[0]);radius=np.linalg.norm(np.fromfile(fp,'<f8',3*n).reshape(n,3),axis=1).max()
    worst=-float('inf');consecutive=0;violations=0
    for key in np.unique(ids):
        z=np.flatnonzero(ids==key);active=np.diff(idx[z])==1
        if not active.any():continue
        rot=t[z,20:29].reshape(-1,3,3);v=t[z,29:32]
        motion=np.linalg.norm(np.diff(v,axis=0),axis=1)+radius*np.linalg.norm(np.diff(rot,axis=0),ord=2,axis=(1,2))
        residual=(abs(np.diff(t[z,13]))-motion)[active]
        consecutive+=len(residual);violations+=int(np.sum(residual>1.e-9))
        worst=max(worst,float(residual.max()))
    assert violations==0,violations
    # Check locations against independent MuJoCo forward kinematics. The
    # pressure is evaluated before integration; the time tag is at step end.
    model=mj.MjModel.from_binary_path(str(trial/'start/live.mjb'));state=mj.MjData(model)
    with np.load(trial/'start/carry.npz')as q:mj.mj_setState(model,state,q['live'],mj.mjtState.mjSTATE_INTEGRATION)
    picked=np.unique(np.r_[np.arange(0,len(t),max(1,len(t)//65)),len(t)-1,np.argmax(t[:,13]),np.argmax(t[:,7]),np.argmax(t[:,8]),np.argmax(t[:,4])])
    delta=0.
    for j in picked:
        state.qpos[:]=body[idx[j]-1,1:];mj.mj_kinematics(model,state)
        a=state.body('socket');b=state.body('ring');inv=b.xmat.reshape(3,3).T
        frame=np.r_[(inv@a.xmat.reshape(3,3)).T.ravel(),inv@(a.xpos-b.xpos)]
        delta=max(delta,float(np.max(abs(t[j,20:32]-frame))))
    assert delta<1.e-9
    # FCL is queried separately per start and for EVERY nonzero response.
    obj=objects(binary);checked=0;failures=[]
    for j,row in enumerate(t):
        if row[13]==0:continue
        ok=fcl_probe(obj,row[20:32],int(row[1]),int(row[2]),row[14:17],row[13])
        if ok!=[True,True,False]:failures.append(dict(index=int(idx[j]),depth_mm=row[13],result=ok))
        checked+=1
    rec=dict(trial=trial.name,activated=True,geometry=digest(binary),partial=partial,
        frames=len(t),first_step=int(idx[0]),last_step=int(idx[-1]),first_s=t[0,0],last_s=t[-1,0],
        admitted_after_lookup=len(over),max_overlap_um=1000.*t[:,13].max(),FCL_tested=checked,
        FCL_disagreements=len(failures),examples=failures[:10],consecutive=consecutive,violations=violations,
        maximum_bound_excess_mm=max(0.,worst),pose_probes=len(picked),pose_error=delta,
        maximum_pitch_mm=float(np.max(abs(t[:,32])))if width==33 else None,
        multiple_planes=int((t[:,4]>1).sum()),max_branches=int(t[:,3].max()),point_error_mm=t[:,7].max(),
        residual_couple_per_N_mm=t[:,8].max(),finger_peaks_in_interval_N=f[idx][:,4::6].max(0).tolist(),
        max_thread_scalar_N=float(m[idx,9].max()),source=params)
    if not partial:
        rec.update(outcome=read(trial/'result.json')['outcome'],result=digest(trial/'result.json'),trace=digest(log))
        if reference:
            rec.update(compare(reference,trial))
            assert (meter(reference)/'m2_steps.f64').stat().st_size//144==idx[0]
    if out:
        out.mkdir(parents=True,exist_ok=True)
        (out/(trial.name+'.json')).write_text(json.dumps(rec,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    print(trial.name,checked,'FCL checks',len(failures),'disagreements',violations,'distance violations',rec['max_overlap_um'],'um',flush=True)
    if failures:raise ValueError(failures[:4])
    return rec
if __name__=='__main__':
    arg=argparse.ArgumentParser(description=__doc__);arg.add_argument('build',type=Path)
    arg.add_argument('trial',type=Path);arg.add_argument('--reference',type=Path);arg.add_argument('--out',type=Path,required=True)
    args=arg.parse_args();verify(args.build,args.trial,args.out,args.reference)
