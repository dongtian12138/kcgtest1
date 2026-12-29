from pathlib import Path
import hashlib,sys,json,os,subprocess as sp,ctypes as ct,tempfile
import mujoco as mj,numpy as np
W=Path(__file__).resolve().parents[2]
R=W.parent
L=R/'L双环境_三指载荷估计与主动卸力'
M=L/'定稿/控制器'
J=R/'连接器模型发布/分支/J599-R1/模型'
TE=J.parents[1]/'TE-D38999-J35-M2'
DATA=W/'模型核验/数据'
TEMP=W/'临时/模型核验'
def sha(path):
    with path.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def init(sample=None):
    sdk=Path(mj.__file__).parent;dll=TEMP/'detent.so'
    src=Path(__file__).parent/'正反转检具.cpp'
    if sample is None:sample=TEMP/'M2/原条件_1693_uniform.mjb'
    lock=json.loads((L/'定稿/源码.json').read_bytes())['完整源码']
    for name,h in lock.items():
        assert sha(M/name)==h,name
    assert mj.__version__=='3.3.7'
    sp.run(['g++','-std=c++17','-O3','-fPIC','-shared','-ffp-contract=off','-I'+str(sdk/'include'),'-I'+str(M/'physics'),'-I'+str(M/'control'),src,sdk/'libmujoco.so.3.3.7','-Wl,-rpath,'+str(sdk),'-o',dll],check=True)
    fn=ct.CDLL(str(dll)).run_probe
    fn.restype=ct.c_int;fn.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_void_p]
    model=mj.MjModel.from_binary_path(str(sample));d=mj.MjData(model)
    def probe(x,hz=7680):
        model.opt.timestep=1./hz
        x=np.ascontiguousarray(x,dtype='d');assert x.ndim==2 and x.shape[1]==5
        y=np.zeros((len(x),9))
        assert fn(model._address,d._address,len(x),x.ctypes.data,y.ctypes.data)==0
        assert np.isfinite(y).all()
        return y
    return probe,model,sample
if __name__=='__main__':
    probe,_,f=init();print(f)
    print(probe([[a,.1,0.,0.,1.]for a in (0,.01,.024,.04,.06,.08) ]))
