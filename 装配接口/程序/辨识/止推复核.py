"""Compare saved solver normal force with an independent normal-only
law and the regularized cone on the exact same motion. No new trajectory."""
from pathlib import Path
import os,sys,hashlib,csv,ctypes as c,math,tempfile,subprocess as sp,argparse,json,re
import numpy as np,mujoco as mj
from 整程 import sha,read
src=Path(__file__).with_name('止推推算.cpp')
def probe(model,r,tape,dest):
    ver=read(tape/'manifest.json');inp=read(tape/'input.json')
    assert sha(r/'manifest.json')==sha(tape/'manifest.json')
    for name in ['start/carry.npz','start/live.mjb','finish/trajectory.csv.poses']:
        assert sha(r/name)==ver[name]
    csvfile=tape/'finish/trajectory.csv';assert sha(csvfile)==ver['finish/trajectory.csv']
    for name in ['physics/mate_tables.hpp','physics/coupling.hpp','finish/continuous.cpp']:
        assert sha(model/name)==inp['source'][name]
    def value(k):
        with (model/'physics/mate_tables.hpp').open()as f:
            for s in f:
                if s.startswith('inline constexpr double '+k+' = '):return float(s.split('=')[1].split(';')[0])
        raise KeyError(k)
    half,mu,collar=[value(k)for k in ['half','bearing_mu','collar']]
    m=mj.MjModel.from_binary_path(str(r/'start/live.mjb'));d=mj.MjData(m)
    mj.mj_setState(m,d,np.load(r/'start/carry.npz')['live'],mj.mjtState.mjSTATE_INTEGRATION)
    assert m.nq==30 and np.allclose(m.jnt_axis[-2:],[[0,0,1],[0,0,1]])and m.nuserdata in (5,16)
    q=d.qpos[-2:].copy();mem=d.userdata[-4:].copy();hz=7680.
    path=np.memmap(r/'finish/trajectory.csv.poses','<f8','r').reshape(-1,31)
    assert abs(path[0,0]-d.time-1./hz)<1.e-7
    names='t index act play spin thrust_normal thrust_mz thrust_min thread_normal seal_normal stop_normal'.split()
    with csvfile.open()as fp:hdr=next(csv.reader(fp))
    data=np.loadtxt(csvfile,delimiter=',',skiprows=1,usecols=[hdr.index(s)for s in names])
    t,action,mode,play,spin,normal,twist,gap,thread,seal,seat=data.T
    ids=np.rint((t-path[0,0])*hz).astype(int);assert ids.min()>=0 and ids.max()<len(path)
    assert abs(path[ids,0]-t).max()<1.e-6 and abs(path[ids,29]-play).max()<1.e-8 and abs(path[ids,30]-spin).max()<1.e-7
    pred=np.empty((len(path),7),'f8')
    with tempfile.TemporaryDirectory()as td:
        f=Path(td)/'press.so';sp.run(['g++','-std=c++17','-O3','-ffp-contract=off','-shared','-fPIC',src,'-o',f],check=True)
        u=c.CDLL(str(f)).predict;u.restype=None
        u.argtypes=[c.c_void_p,c.c_int,c.c_void_p,c.c_void_p,c.c_double,c.c_double,c.c_double,c.c_void_p]
        u(path.ctypes.data,len(path),q.ctypes.data,mem.ctypes.data,half,mu,collar,pred.ctypes.data)
    assert np.isfinite(pred).all()
    base,cone,mt,openN,slip,work,entered=pred[ids].T
    assert abs(base-80000*np.maximum(abs(play)-half,0)).max()<1.e-5
    error=normal-base;cone_error=normal-cone
    # Log the finite-precision endpoint coordinate also used for the
    # elastic check. A 10^-7 mm band avoids categorising roundoff as air.
    g=half-np.abs(path[ids,29]);hit=(g>1.e-7)&(normal>1.e-5)
    def block(w):
        if not np.any(w):return None
        n=int(np.sum(w));ii=np.flatnonzero(w)[np.argmax(abs(error[w]))]
        return dict(rows=n,original_max_N=float(normal[w].max()),positive_gap_loaded_count=int((hit&w).sum()),
                max_load_in_positive_gap_N=float(normal[hit&w].max(initial=0.)),max_loaded_gap_um=float(g[hit&w].max(initial=0.)*1000),
                mean_abs_elastic_error_N=float(abs(error[w]).mean()),max_abs_elastic_error_N=float(abs(error[w]).max()),
                peak_step_index=int(ids[ii]),peak_time_s=t[ii],peak_action=int(action[ii]),peak_signed_error_N=error[ii],
                mean_abs_cone_error_N=float(abs(cone_error[w]).mean()),max_abs_cone_error_N=float(abs(cone_error[w]).max()))
    rec=dict(name=r.name,source=sha(r/'manifest.json'),model=sha(model/'model_provenance.json'),
             program=sha(Path(__file__)),kernel=sha(src),forces=sha(csvfile),state=ver['finish/trajectory.csv.poses'],
             integration_steps=len(path),sampled_rows=len(ids),axial_N_per_mm=80000.,friction=mu,half_mm=half,
             collar_mm=collar,all_saved=block(np.ones(len(t),bool)),turn=block(mode==6),test_action=block(mode==5),
             separated_3s=block(t>=t[-1]-3.)if read(r/'result.json').get('hold')else None,
             max_cone_predicted_positive_N=float(pred[:,3].max()),net_positive_shear_energy_J=float(pred[:,5].clip(0).sum()),
             scope='Force observations use the original decimated physical rows. The fast cone reconstruction uses the recorded states. It is not a force sensor or a new run.')
    out=dest/'止推复核';out.mkdir(parents=True,exist_ok=True)
    points=np.unique(np.r_[np.argmax(abs(error)),np.argmax(abs(cone_error)),np.argmax(normal),np.argmax(normal*hit),np.argsort(abs(error))[-20:],np.flatnonzero(hit)[:80]])
    report=out/(r.name+'.csv')
    np.savetxt(report,np.column_stack([ids,t,action,mode,g*1000.,normal,base,cone,error,cone_error,thread,seal,seat])[points],
             fmt='%.14g',comments='',delimiter=',',header='step_zero,t,action,mode,end_gap_um,observed_N,elastic_N,cone_N,diff_N,cone_diff_N,thread_N,seal_N,stop_N')
    rec['samples']=sha(report)
    (out/(r.name+'.json')).write_text(json.dumps(rec,indent=1,allow_nan=False,ensure_ascii=False)+'\n')
    print(r.name,rec['all_saved'],flush=True)
if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    a=argparse.ArgumentParser(description=__doc__)
    for name in ('model','r','tape','dest'):a.add_argument(name,type=Path)
    d=a.parse_args();probe(d.model.resolve(),d.r.resolve(),d.tape.resolve(),d.dest.resolve())
