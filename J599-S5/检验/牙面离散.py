"""Isolate the sensitivity of a distributed finite-thread quadrature.
Rebuild only a local copy. Keep the total normal spring/damping per 360 degrees.
Sector width is the only changed discretisation. Not a fitted material coefficient.
The archived initial states have already seen the entire approach in the 12-sector
solver, so this is a local jump test. It is not a new approach history.
"""
import tempfile,sys,ctypes as ct,importlib.util,shutil,hashlib,csv,json,os,math,argparse
from pathlib import Path
import numpy as np
from 连续台架 import root,plan,mj,names,motion,sha
from 装载连续 import bench
def rep(x,u,w,n=1):
 assert x.count(u)==n,(u,n,x.count(u))
 return x.replace(u,w)
def mod(d):
    loader=importlib.util.spec_from_file_location('sector_full',d/'装载连续.py')
    module=importlib.util.module_from_spec(loader);loader.loader.exec_module(module)
    return module
def ready(d,k):
    # Temporary files, no writes in the production directory.
    src=root/'装配'/k
    for name in ['finish','physics','control']:shutil.copytree(src/name,d/name,ignore=shutil.ignore_patterns('bin','__pycache__','*.so'))
    shutil.copyfile(src/'model_provenance.json',d/'model_provenance.json')
    # Archived starts use the 12-sector prototype of the same contact laws.
    # Reconstruct only these four differing files before changing the integration grid.
    leaf=root/'验证/离散/原方程'
    for name in ['surface.hpp','crossing.hpp','plant.hpp']:
        shutil.copyfile(leaf/name,d/'finish'/name)
    p=d/'finish/surface.hpp';s=p.read_text()
    s=rep(s,'struct Scene {','inline thread_local int nqring=12;\nstruct Scene {')
    s=rep(s,'*(12./(2.*3.141592653589793))','*(double(nqring)/(2.*3.141592653589793))',2)
    s=rep(s,'12*side+min(11,idx)','nqring*side+min(nqring-1,idx)',2)
    s=rep(s,'local_support[min(11,idx)]','local_support[min(nqring-1,idx)]')
    s=rep(s,'contacts.resize(36)','contacts.resize(3*nqring)')
    s=rep(s,'std::array<std::vector<Point>,12>','std::array<std::vector<Point>,192>');p.write_text(s)
    p=d/'finish/crossing.hpp';s=p.read_text()
    s=rep(s,'std::array<int,12> head','std::array<int,192> head')
    s=s.replace('%12','%nqring').replace('sector+11','sector+nqring-1')
    s=rep(s,'j<36;j+=12','j<3*nqring;j+=nqring');p.write_text(s)
    p=d/'finish/plant.hpp';s=p.read_text();s=rep(s,'flank?12.:32.','flank?double(threaded::nqring):32.',2);p.write_text(s)
    p=leaf/'连续求解.cpp'
    s=rep(p.read_text(),'thread?12.:32.','thread?double(threaded::nqring):32.',2)
    (d/p.name).write_text(s+'\nextern "C" void set_ring(int n){threaded::nqring=n;}\n')
    p=Path(__file__).with_name('装载连续.py')
    s=rep(p.read_text(),'    return f\ndef bench','    f.set_ring=lib.set_ring; f.set_ring.argtypes=[ct.c_int]; f.set_ring.restype=None\n    return f\ndef bench')
    (d/p.name).write_text(s)
    return mod(d).build(d,False,True)
def sample(x,hz):
    t=x[:,0];dx=np.diff(x[:,[77,78]],axis=0)*hz
    # Unit quaternion relative rotation, expressed in world coordinates.
    q=x[:,79:83];a,b=q[1:],q[:-1]
    rot=2*hz*(-a[:,:1]*b[:,1:]+b[:,:1]*a[:,1:]-np.cross(a[:,1:],b[:,1:]))
    a=dx[:,0];ratio=np.dot(a[:-1]-a.mean(),a[1:]-a.mean())/(np.linalg.norm(a[1:]-a.mean())*np.linalg.norm(a[:-1]-a.mean())+1e-30)
    return dict(body_vx_lag1=ratio,lateral_rms_mm_s=np.sqrt(np.mean((dx*dx).sum(1))),tilt_rms_rad_s=np.sqrt(np.mean((rot[:,:2]*rot[:,:2]).sum(1))),vx_std_mm_s=np.std(a),input_Nm=np.mean(x[:,5]),max_load_Nm=max(x[:,5]),
        angular_speed_rad_s=np.mean(x[:,4]),shoulder_N=np.mean(x[:,7]),end_shoulder_N=x[-1,7],min_shoulder_N=min(x[:,7]),D_mm=x[-1,1],x_mm=x[-1,2],thread_N=np.mean(x[:,6]),torque_thread_Nm=np.mean(x[:,46]),guide_N=np.mean(x[:,19]),mean_contact_rows=np.mean(x[:,10]),
        strip_N=np.mean(x[:,51]),pin_N=np.mean(x[:,49]),steps=len(x),max_residual_N=max(x[:,29]),peak_slide_error_N=max(x[:,103]))
def trial(k,dest,widths):
 for name in ['BENCH_KEEP_FREE','BENCH_MAX_CLOSING_NM','J35_BEARING_LOG','B4_M2_TRACE']:os.environ.pop(name,None)
 folder=root/'验证/离散';p=folder/(k+'_起点.npz')
 with np.load(p,allow_pickle=False)as file:
    q=file['state'];h=file['history'];T=float(file['start']);hz=int(file['hz']);cmd=file['drive'];ref=file['ref']
 results=[];dest.mkdir(exist_ok=True,parents=True);mdl=root/'装配'/k
 with tempfile.TemporaryDirectory()as td:
    fn=ready(Path(td),k)
    m=bench(mdl,False);m.opt.timestep=1./hz
    for n in widths:
        assert n in (12,24,48,96,192)
        fn.set_ring(n)
        d=mj.MjData(m);mj.mj_setState(m,d,q,mj.mjtState.mjSTATE_INTEGRATION)
        assert abs(d.time-T)<1.e-7
        a=motion(mdl/'finish/socket.bin',m,d,fn,cmd,1920,history=h.copy())
        assert np.isfinite(a).all() and len(a)==len(cmd)
        assert np.array_equal(a[:,21],a[:,24]) and np.array_equal(a[:,21],a[:,25])
        diff=np.max(abs(a-ref));print('grid',k,n,'full ref max diff',diff,flush=True)
        if n==12:assert np.array_equal(a,ref)
        i=round(len(a)*.20);j=np.flatnonzero(a[:,7]==0)
        row=dict(case=k,hz=hz,sectors=n,step_width_deg=360/n,source_sha=sha(p),discard_ms=1000*i/hz,
            first_open_s=(a[j[0],0]-T if len(j)else None),start_s=T,end_s=a[-1,0],**sample(a[i:],hz))
        print(k,n, 'tilt,lag1,drive,stop',*[round(row[y],7)for y in ['tilt_rms_rad_s','body_vx_lag1','input_Nm','end_shoulder_N']],flush=True)
        results.append(row);np.savez_compressed(dest/f'{k}_{n}.npz',trace=a,channels=names)
 with (dest/f'{k}_离散.csv').open('w',encoding='utf-8-sig',newline='')as fp:
    w=csv.DictWriter(fp,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
if __name__=='__main__':
 if not __debug__:raise RuntimeError('assertions required')
 p=argparse.ArgumentParser();p.add_argument('case',choices=list('ABC'));p.add_argument('--dest',type=Path,required=True)
 args=p.parse_args();trial(args.case,args.dest,[12,24,48,96])
