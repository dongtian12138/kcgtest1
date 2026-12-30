"""Same physical regrasp, same authorization and supervisor. Test whether
raising the squeeze in response to a large twist is counterproductive on
the knurled ring. Run only from a retained station; never a trial score."""
from pathlib import Path
import os,sys,subprocess as sp,shutil,json,csv,time,math
import numpy as np
from 换握测高 import parent,sha,read,base,one
from 几何 import flags
here=Path(__file__).resolve().parent
def compile_only(model,template,dest):
    import mujoco as mj
    assert mj.__version__=='3.3.7'
    meta=read(template/'plan.json')
    assert sha(model/'model_provenance.json')==meta['model']
    assert sha(template/'probe.cpp')==meta['patched'] and sha(template/'load_guard.hpp')==meta['guard']
    assert sha(template/'overlap.o')==meta['device']
    dest.mkdir(parents=True)
    for k in ['overlap.o','plant.hpp','parallel.hpp','check.hpp','surface.hpp','station.hpp','crossing.hpp','probe.cpp','overlap.cu']:
        shutil.copyfile(template/k,dest/k)
    s=(template/'load_guard.hpp').read_text()
    key='                const double T=std::max(std::abs(e.twist),.55);'
    s=one(s,key,'''                const bool loaded_land=flat_finish && turn;
                // When the working surface can transmit a moment by shape,
                // a larger wrist reaction need not request a tighter grip.
                const double T=loaded_land?.55:std::max(std::abs(e.twist),.55);''')
    (dest/'load_guard.hpp').write_text(s)
    sdk=Path(mj.__file__).resolve().parent;lib=dest/'probe.so'
    sp.run(['g++','-std=c++17','-march=native','-fPIC','-shared','-O3','-ffp-contract=off','-I'+str(sdk/'include'),
            *['-I'+str(model/q)for q in ['finish','physics','control']],dest/'probe.cpp',*flags(dest),sdk/'libmujoco.so.3.3.7',
            '-Wl,-rpath,'+str(sdk),'-o',lib],check=True)
    meta.update(lib=sha(lib),guard=sha(dest/'load_guard.hpp'),parent=sha(template/'plan.json'),compared=sha(Path(__file__)))
    (dest/'plan.json').write_text(json.dumps(meta,indent=1,ensure_ascii=False)+'\n')
def run(model,trial,src,dest):
    k=read(src/'policy.json');meta=read(dest/'plan.json');turn=k['at']+15
    assert k['target']>24.6 and k['input']==sha(trial/'input.json')
    assert read(src/'run.json')['warnings']==[] and k['lib']==sha(src.parent/'probe.so')
    assert meta['model']==sha(model/'model_provenance.json') and meta['lib']==sha(dest/'probe.so')
    assert meta['compared']==sha(Path(__file__)) and meta['manifest']==sha(trial/'manifest.json')
    if shutil.disk_usage(dest).free<310*2**30:raise OSError('300 GiB reserve')
    p=dest/'steady';p.mkdir()
    r=p/'source';r.mkdir();(r/'finish').mkdir()
    for f in ('start','harness.json','wire_contact.json','finish/request.json'):(r/f).symlink_to(trial/f)
    station=src/f'trace.csv.at_{turn}';shutil.copyfile(station,r/'finish'/f'trajectory.csv.at_{turn}')
    env=dict(os.environ,J35_OPEN_PHASE_DEG=str(k['offset']),J35_WINDOW_THREAD='1',J35_BEARING_LOG=str(p/'bearing.f64'),
        J35_REGISTRATION_MM=str(k['target']),J35_ORIGIN_TURN=str(k['at']),J35_COMMAND_N=str(k['press']),J35_SINGLE_TEST='1',
        OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    for h in ('PYTHONPATH','PYTHONOPTIMIZE','PYTHONHOME','KCG_ORIGINAL','J35_COMPARE_MOTOR','J35_REPLAY_END','F_ORBIT_LEDGER','J35_LOWER_BAND'):env.pop(h,None)
    k.update(first=turn,trial='steady',station=sha(station),lib=meta['lib'],parent=sha(src/'policy.json'))
    (p/'policy.json').write_text(json.dumps(k,indent=1)+'\n')
    clock=time.monotonic()
    sp.run([sys.executable,'-Bu',Path(parent.__file__).resolve(),'child',model,r,p,str(turn),dest/'probe.so'],env=env,cwd=model,check=True)
    status=read(p/'run.json')
    print('station',turn,'result',status['decision'],round(time.monotonic()-clock,2))
    assert not status['warnings']
def verify(src,dest):
    p=dest/'steady';k=read(p/'policy.json');at=k['first']
    assert k['station']==sha(src/f'trace.csv.at_{at}')
    with open(src/'trace.csv.forces')as f:head=sum(int(r['steps'])for r in csv.DictReader(f)if int(r['index'])<at)
    def sig(x,file,n):return np.memmap(x/file,'<f8','r').reshape(-1,n)
    ref=sig(src,'trace.csv.guard',78);u=sig(p,'trace.csv.guard',78)
    begin=np.where(ref[:,1]==at)[0][0];v=ref[begin:]
    assert v[0,0]==u[0,0]
    take=min(len(u),len(v))
    diff=np.where(np.any(v[:take]!=u[:take],axis=1))[0]
    assert len(diff) and diff[0]>0
    n=int(diff[0]);assert np.array_equal(v[n,:43],u[n,:43])
    shared=int(u[n,0]-u[0,0]+32)
    hashes={}
    for name,cols,delta,count in [('thread.f64',18,head,shared),('2.f64',22,head,shared),('bearing.f64',9,head,shared),
           ('trace.csv.mesh',4,head,shared),('trace.csv.poses',31,head,shared),('trace.csv.guard',78,begin,n),('trace.csv.sensing',14,begin,n+1)]:
        a=sig(src,name,cols)[delta:delta+count];b=sig(p,name,cols)[:count]
        assert len(a)==count and a.tobytes()==b.tobytes(),name
        import hashlib
        hashes[name]=dict(rows=count,digest=hashlib.sha256(a.tobytes()).hexdigest())
    obj=dict(identical=hashes,physical_steps=shared,unchanged_packets=n,step=int(u[n,0]),different_output=np.flatnonzero(v[n]!=u[n]).tolist(),
        initial=sha(src/'policy.json'),alternative=sha(p/'policy.json'),sensor_before_divergence=True)
    (p/'paired.json').write_text(json.dumps(obj,indent=1)+'\n')
    print(obj['physical_steps'],n,obj['different_output'])
if __name__=='__main__':
    assert __debug__
    m,r,src,dest=[Path(f).resolve()for f in sys.argv[1:5]]
    if not (dest/'plan.json').exists():compile_only(m,src.parent,dest)
    if not (dest/'steady/run.json').exists():run(m,r,src,dest)
    verify(src,dest)
