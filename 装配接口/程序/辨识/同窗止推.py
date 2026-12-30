"""A bounded closed-loop diagnostic from one archived L station. Keep all
future actions in the controller table. Stop before a selected later action.
There are no substituted hand positions or socket loads."""
from pathlib import Path
import sys,os,json,argparse,csv,resource,subprocess as sp,hashlib,tempfile
import numpy as np,mujoco as mj
from 整程 import sha,read,base
from 止推校正 import once
def measure(t,x,stop,builder):
    at=read(t/'input.json');old=read(t/'manifest.json')
    for f in ['start/live.mjb','start/arm.mjb','start/carry.npz','finish/request.json','finish/trajectory.csv.forces','finish/trajectory.csv.at_'+str(x)]:
        assert sha(t/f)==old[f],f
    rows=[j for j in csv.DictReader((t/'finish/trajectory.csv.forces').open())if int(j['index'])>=0]
    assert 0<x<stop and any(int(v['index'])==x for v in rows)
    first=sum(int(k['steps'])for k in rows if int(k['index'])<x)
    assert first%32==0
    return first
def compile(model,work,stop):
    src=(model/'finish/continuous.cpp').read_text()
    code='    for(int j=at;j<count;j++){'
    src=once(src,code,code+f'\n        if(j=={stop})return;')
    sdk=Path(mj.__file__).resolve().parent
    (work/'observe.cpp').write_text(src)
    obj=work/'observer.so'
    sp.run(['g++','-O3','-fPIC','-ffp-contract=off','-std=c++17','-march=native','-shared',
        '-I'+str(sdk/'include'),*['-I'+str(model/p)for p in ['finish','physics','control']],
        work/'observe.cpp',sdk/'libmujoco.so.3.3.7','-Wl,-rpath,'+str(sdk),'-o',obj],check=True)
    return obj
def mm(p,w):return np.memmap(p,'<f8','r').reshape(-1,w)
def run(model,t,x,stop,folder,out,recover):
    meta=read(model/'model_provenance.json');fix=meta['axial_bearing'];actual=read(t/'input.json')['source']
    for k,h in actual.items():
        if k not in set(fix['changed'])|{'model_provenance.json'}:assert sha(model/k)==h,k
    head=measure(t,x,stop,meta)
    name=f"{t.name}_{x}_{stop-1}_"+('corrected'if fix['resolve']else'original')
    print('starting',name,head,flush=True)
    w=folder/name;out.mkdir(exist_ok=True,parents=True)
    if not recover:
        w.mkdir(parents=True)
        lib=compile(model,w,stop)
        env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',J35_WINDOW_THREAD='1',
           J35_BEARING_LOG=str(w/'thrust.f64'),PYTHONDONTWRITEBYTECODE='1',MKL_NUM_THREADS='1')
        for k in ('PYTHONPATH','KCG_ORIGINAL','J35_COMPARE_MOTOR','J35_REPLAY_END','F_ORBIT_LEDGER'):env.pop(k,None)
        if (t/'orbit.json').exists():env['F_ORBIT_LEDGER']=str(w/'orbit.f64')
        begin=resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime
        sp.run([sys.executable,'-Bu',base/'程序/短窗复核.py','--internal',model,t,w,str(x),'4',lib],
          cwd=model,env=env,check=True)
        (w/'cpu.txt').write_text(str(resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime-begin))
    assert not read(w/'run.json')['warnings']
    s=mm(w/'2.f64',22);n=len(s);P=mm(w/'thrust.f64',9);h=mm(w/'thread.f64',18)
    assert n==len(P)==len(h)>0 and np.all(np.isfinite(P))
    assert np.max(abs(s[:,0]-P[:,0]))<2.e-7
    q=mm(w/'trace.csv.poses',31)
    assert np.max(abs(P[:,3]-80000.*np.maximum(np.abs(q[:,29])-.5,0.)))<1.e-6
    same={}
    for k,ref,cols,step in [('thread.f64','m2_steps.f64',18,1),('trace.csv.poses','trajectory.csv.poses',31,1),('trace.csv.guard','trajectory.csv.guard',78,32),
                   ('trace.csv.sensing','trajectory.csv.sensing',14,32)]:
        a=mm(w/k,cols);b=mm(t/'finish'/ref,cols)[head//step:head//step+len(a)]
        count=min(len(a),len(b));flags=np.any(a[:count]!=b[:count],axis=1)
        prefix=int(np.argmax(flags))if flags.any()else count
        if not fix['resolve']:assert not flags.any() and count==len(a),(k,prefix,count)
        same[k]=dict(original_prefix_rows=prefix,rows=len(a),sha256=sha(w/k))
    z=read(w/'run.json')
    with (w/'trace.csv.forces').open()as f:seq=[k for k in csv.DictReader(f)if int(k['index'])>=0]
    assert seq[0]['index']==str(x) and int(seq[-1]['index'])<stop
    g=mm(w/'trace.csv.guard',78)
    b=read(t/'manifest.json')
    receipt=dict(name=t.name,branch=name,observation_only=True,reference=sha(t/'result.json'),cut_before=stop,from_action=x,
        step_start=head,protocol=sha(t/'input.json'),source=sha(model/'model_provenance.json'),revision=fix,
        observer=sha(w/'observe.cpp'),script=sha(Path(__file__)),station=b['finish/trajectory.csv.at_'+str(x)],
        unchanged_controller=sha(model/'finish/continuous.cpp'),unchanged_guard=sha(model/'control/load_guard.hpp'),
        samples=same,steps=n,result_code=z['code'],pre_contact_gap_load_N=P[:,8].max(),
        mean_abs_pressure_error_N=P[:,4].mean(),peak_abs_pressure_error_N=P[:,4].max(),max_air_N=P[:,5].max(),
        open_at_1e_7_mm_N=P[:,6].max(),steps_open_at_1e_7_mm=int(np.sum(P[:,6]>1.e-5)),max_friction_excess_N=P[:,7].max(),
        seat_N=h[:,10].max(),thread_N=h[:,9].max(),seal_N=h[:,14].max(),min_mm=h[:,16].min(),max_mm=h[:,16].max(),
        last_mm=h[-1,16],spin_change_from_first_deg=np.rad2deg(q[-1,30]-q[0,30]),f123_N=s[:,[19,13,7]].max(axis=0).tolist(),
        alerts=g[g[:,71]!=0][:,[0,1,71]].tolist(),pressure_sha=sha(w/'thrust.f64'))
    k=np.unique(np.r_[np.arange(0,n,32),n-1,np.argmax(P[:,4]),np.argmax(P[:,6]),np.argmax(s[:,[19,13,7]],axis=0)])
    page=out/(name+'.csv')
    np.savetxt(page,np.column_stack([k,P[k][:,[0,2,3,4,5,6,7]],h[k][:,[16,9,10,14]],s[k][:,[19,13,7]]]),
         fmt='%.13g',delimiter=',',comments='',header='step_local,t_s,N_solved,N_elastic,error_N,air_N,air_N_beyond_roundoff,excess_N,depth_mm,thread_N,shoulder_N,seal_N,F1_N,F2_N,F3_N')
    receipt['page']=sha(page)
    (out/(name+'.json')).write_text(json.dumps(receipt,ensure_ascii=False,allow_nan=False,indent=1)+'\n')
    print(name,n,n/float((w/'cpu.txt').read_text()),P[:,4].max(),P[:,6].max(),receipt['f123_N'],flush=True)
if __name__=='__main__':
    if not __debug__:raise SystemExit('assertions required')
    a=argparse.ArgumentParser(description=__doc__)
    for k in ('model','trial','work','out'):a.add_argument(k,type=Path)
    a.add_argument('--start',type=int,required=True);a.add_argument('--before',type=int,required=True);a.add_argument('--recover',action='store_true')
    d=a.parse_args();run(d.model.resolve(),d.trial.resolve(),d.start,d.before,d.work.resolve(),d.out.resolve(),d.recover)
