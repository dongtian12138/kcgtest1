"""Time the independent contact-list replay. Only the local collision step
is timed. Does not measure full-run speed and never changes the score."""
from pathlib import Path
import tempfile,sys,subprocess as sp,os,ctypes as c,argparse,json,hashlib
import numpy as np,mujoco as mj
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from 整程 import sha,read
def run(models,trials,out,n):
    sdk=Path(mj.__file__).resolve().parent
    assert mj.__version__=='3.3.7'
    src=here/'位姿核对.cpp';axis=models/'TE/模型/physics/axis_filter.hpp'
    result=[]
    with tempfile.TemporaryDirectory()as w:
        so=Path(w)/'test.so'
        sp.run(['g++','-shared','-march=native','-O3','-std=c++17','-ffp-contract=off','-fPIC',
             src,'-I'+str(axis.parent),'-I'+str(sdk/'include'),sdk/'libmujoco.so.3.3.7','-Wl,-rpath,'+str(sdk),'-o',so],check=True)
        fn=c.CDLL(str(so)).sample_compare;fn.restype=c.c_int;fn.argtypes=[c.c_void_p,c.c_void_p,c.c_void_p,c.c_int,c.c_void_p]
        for item in trials:
            # A moving recording may supply a finite, explicitly marked prefix.
            tokens=item.rsplit(',',1);r=Path(tokens[0]);model=models/r.name.split('_')[0]/'模型'
            assert sha(model/'physics/axis_filter.hpp')==sha(axis)
            p=r/'finish/trajectory.csv.poses';available=p.stat().st_size//248
            size=int(tokens[1])if len(tokens)==2 else available
            assert n<=size<=available
            selected=np.linspace(0,size-2,n).astype(int)
            q=np.memmap(p,'<f8','r',shape=(size,31))[selected].copy()
            m=mj.MjModel.from_binary_path(str(r/'start/live.mjb'));d=mj.MjData(m);m.opt.timestep=1./7680
            with np.load(r/'start/carry.npz')as initial:mj.mj_setState(m,d,initial['live'],mj.mjtState.mjSTATE_INTEGRATION)
            a=np.zeros(6);status=fn(m._address,d._address,q.ctypes.data,n,a.ctypes.data)
            assert status==0 and a[5]==n,(r.name,status,a)
            v=dict(name=r.name,prefix_steps=size,loads_sha=sha(r/'input.json'),assembly=sha(model/'model_provenance.json'),
                   state_sha=sha(r/'start/live.mjb'),frames=n,positions=hashlib.sha256(q.tobytes()).hexdigest(),
                   native_us=a[0]/n,indexed_us=a[1]/n,contact_count=int(a[2]),loaded_frames=int(a[3]),
                   mean_wall_cells=a[4]/n,matched=True)
            result.append(v);print(r.name,size,int(a[2]),round(a[0]/a[1],2),flush=True)
    record=dict(samples=result,original_axis_filter=sha(axis),code=sha(Path(__file__)),test=sha(src),solver=sha(here/'内壁.hpp'),
                version=mj.__version__,scope='Stationary mj_step1 comparison, no integration and no grade')
    out.parent.mkdir(exist_ok=True,parents=True)
    out.write_text(json.dumps(record,indent=1,ensure_ascii=False,allow_nan=False)+'\n')
if __name__=='__main__':
    if not __debug__:raise SystemExit('verification requires assertions')
    a=argparse.ArgumentParser();a.add_argument('models',type=Path);a.add_argument('out',type=Path);a.add_argument('trials',nargs='+')
    a.add_argument('--n',default=1024,type=int)
    d=a.parse_args();run(d.models.resolve(),d.trials,d.out,d.n)
