"""Portable replication from only the files tracked on the research branch."""
import math,json,argparse,csv,tempfile,sys,ctypes as ct,subprocess as sp,hashlib
from pathlib import Path
import numpy as np,mujoco as mj
P=Path(__file__).resolve().parent
A=P/'M2'
sys.path.insert(0,str(P/'J599'))
from j599.lock import detent
def build(t,name):
    sdk=Path(mj.__file__).parent
    lib=t/(name+'.so')
    sp.run(['g++','-std=c++17','-O3','-ffp-contract=off','-march=native','-fPIC','-shared','-I'+str(sdk/'include'),'-I'+str(A),'-I'+str(P.parent/'工具'),A/(name+'.cpp'),sdk/'libmujoco.so.3.3.7','-Wl,-rpath,'+str(sdk),'-o',lib],check=True)
    return ct.CDLL(str(lib))
def check(t):
    m=mj.MjModel.from_xml_path(str(A/'connector.xml'))
    d=mj.MjData(m);m.opt.timestep=1./7680
    fn=build(t,'reaction').run_probe
    fn.restype=ct.c_int;fn.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_void_p]
    n=9600;theta=(np.arange(n)+.5)*2*np.pi/n
    a=np.zeros((2*n,5))
    a[:,0]=np.tile(theta,2);a[:,1]=np.repeat(np.deg2rad([13.,-13.]),n);a[::97,4]=1
    r=np.zeros((2*n,9))
    assert fn(m._address,d._address,len(a),a.ctypes.data,r.ctypes.data)==0
    j=detent(theta)
    data=np.c_[r[:n,0],-r[n:,0],.001*j['forward_Nmm'],-.001*j['reverse_Nmm']]
    ref=np.loadtxt(P.parent/'数据/整周阻矩.csv',delimiter=',',skiprows=1)[:,1:5]
    delta=abs(data-ref).max()
    print('M2 and R1, mean resistance, N m',data.mean(0),'maximum archived difference',delta)
    assert delta<1.e-7 and abs(data[:,::2]-data[::-1,1::2]).max()<1.e-7
def rotate(t,pins,phase):
    m=mj.MjModel.from_xml_path(str(A/'bench.xml'));d=mj.MjData(m)
    fn=build(t,'driven').run_pair
    fn.argtypes=[ct.c_void_p]*2+[ct.c_char_p,ct.c_void_p,ct.c_char_p,ct.c_char_p];fn.restype=ct.c_int
    params=np.array([15 if pins else 9,30.,2.,phase,10.,.022,1.2,2.],dtype='d')
    file=t/'bench.f64';err=ct.create_string_buffer(512)
    assert fn(m._address,d._address,bytes(A/'socket.bin'),params.ctypes.data,bytes(file),err)==0,err.value
    a=np.fromfile(file,'d').reshape(-1,31)
    assert np.isfinite(a).all() and np.abs(a[:,29]).max()<1.e-7
    if not pins:assert not a[:,17:19].any()
    for k,s in [(1,1),(3,-1)]:
        x=a[(a[:,1]==k)&(a[:,5]>=10.)&(a[:,5]<11.2)]
        u=x[:,2];v=x[:,8]*s;p=u*2*np.pi/3.75
        X=np.stack([np.ones(len(u)),(u-u.mean())/max(1.,np.ptp(u))]+[f(i*p)for i in (1,2,3)for f in (np.sin,np.cos)],axis=1)
        y=np.linalg.lstsq(X,v,rcond=None)[0]
        print('direction',s,'mean N m',v.mean(),'96 cycles/rev Fourier amplitude N m',np.hypot(*y[2:4]))
    print('archive hash (same compiler and CPU only)',hashlib.sha256(file.read_bytes()).hexdigest())
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--motion',choices=('empty','full'));p.add_argument('--phase',type=float,choices=(0.,60.),default=0.)
    opt=p.parse_args()
    if not __debug__ or mj.__version__!='3.3.7':raise RuntimeError('Use MuJoCo 3.3.7 and assertions')
    with tempfile.TemporaryDirectory()as folder:
        check(Path(folder))
        if opt.motion:rotate(Path(folder),opt.motion=='full',opt.phase)
