"""Portable component checks. Python 3.12 + NumPy. --mujoco adds one freely moving ring fixture."""
import sys,json,math,tempfile,os
from pathlib import Path
import numpy as np
from j599 import config,data,read_axes
from j599.helix import h,pair,LEAD,backlash
from j599.facets import read_pair
from j599.gauge import Clearance
from j599.components import seal,collar,centered_keys,angular_slack,shield_force
from j599.reduced import cell,axial
from j599.lock import detent,sliding_load
from j599.insert import array_wrench

def portable():
    pts=read_axes()
    assert pts.shape==(128,2) and len(np.unique(pts,axis=0))==128
    assert len(json.loads((data/'parts.json').read_text()))==28
    g=Clearance();a,b=pair()
    assert g.backlash>0. and abs(g.backlash-.1906410589)<1.e-8
    hit=[]
    for phi in np.arange(0.,120.,.7):
        t=np.radians(phi);z=g.first(t)
        assert np.isclose(z,g.first(t+math.tau/3),atol=1.e-9,rtol=0.)
        assert g.signed(z-.001,t)>0. and g.signed(z+.001,t)<0.
        hit.append(z)
        y=g.intervals(t)
        assert abs((y[2][0]-y[1][1])-g.backlash)<1.e-7
    stats=[]
    for (v,f),tooth in zip(read_pair(data/'表面'/'threads_0.50.bin'),pair()):
        assert np.all(f>=0) and f.max()<len(v) and np.isfinite(v).all()
        areas=np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]])
        assert np.min(np.linalg.norm(areas,axis=1))>1.e-10
        vol=(areas*v[f[:,0]]).sum()/6
        assert abs(vol/3/tooth.volume()-1.)<1e-4
        edges=f[:,[[0,1],[1,2],[2,0]]].reshape(-1,2)
        e=edges[:,0].astype(np.int64)*len(v)+edges[:,1]
        reverse=edges[:,1].astype(np.int64)*len(v)+edges[:,0]
        assert np.array_equal(np.sort(e),np.sort(reverse)) and len(np.unique(e))==len(e)
        stats.append(len(f))
    assert min(centered_keys(np.deg2rad(.4))['right_mm'])>0 and min(centered_keys(np.deg2rad(.46))['right_mm'])<0
    s=config['shell']
    c=collar(s['shoulder'],0.)
    assert c['red_band_cover_mm']>0 and c['metal_gap_mm']==0. and c['seal_compression_mm']>0.
    assert seal(s['seal_initial'])['force_N']==0 and seal(s['shoulder'])['force_N']>0
    assert shield_force(.2495)>0.
    u=sliding_load(np.linspace(0,.7,100),-2.,.1)
    assert u['dissipation_mW'].min()>=0
    # One isolated populated insert at one position, no time sequence.
    p=array_wrench(12.62,sliding=1)
    assert p['engaged_leaves_cells']==128 and abs(p['force_N'][2]-128*cell(12.62)['drag_N'])<1.e-8
    print('128 对针位、三头内外牙、五键、止推、密封和插芯静态检具均已读取。')
    print('接触面三角形',sum(stats),'  轴向齿侧间隙 %.6f mm'%g.backlash)
    print('名义键位周向单侧余量 %.5f°'%min(angular_slack()))
    print('同轴单针滑动退出估计 %.4f N，整列滑动估计 %.2f N'%(cell(12.62)['drag_N'],p['force_N'][2]))
    print('小量规滑动估计 %.4f N，历史最小分离力参照 %.4f N。摩擦尚未标定。'%(cell(12.62,diam=.7493,gauge=True)['drag_N'],.7*4.4482216152605/16))
def measure():
    import ctypes as ct,subprocess as sp,mujoco as mj
    if not sys.platform.startswith('linux'):raise RuntimeError('The supplied shared-library build targets Linux.')
    sdk=Path(mj.__file__).resolve().parent;folder=data/'检具'
    m=mj.MjModel.from_xml_path(str(folder/'ring.xml'))
    assert (m.nq,m.nv,m.nbody,m.nmesh,m.ngeom)==(2,2,2,2,2)
    assert m.nmeshface==42210 and np.allclose(m.opt.gravity,[0,0,-9810])
    d=mj.MjData(m)
    sdk_lib=sdk/('libmujoco.so.'+mj.__version__)
    if not sdk_lib.exists():raise FileNotFoundError('Requires the MuJoCo Linux Python distribution with headers.')
    with tempfile.TemporaryDirectory(prefix='j599_gauge_')as tmp:
        obj=Path(tmp)/'rotor.so'
        sp.run([os.environ.get('CXX','g++'),'-std=c++17','-fPIC','-shared','-O3','-ffp-contract=off','-I'+str(data/'力学/mesh'),
            '-I'+str(sdk/'include'),str(folder/'ring.cpp'),str(sdk_lib),'-Wl,-rpath,'+str(sdk),'-o',str(obj)],check=True)
        fn=ct.CDLL(str(obj)).passive
        P,S,I=ct.c_void_p,ct.c_char_p,ct.c_int;fn.argtypes=[P,P,S,I,I,P,P,S];fn.restype=I
        # Loading starts with opposite thread flanks separated. No axial kinematic relation.
        g=Clearance()
        t=np.deg2rad(17.938);iv=g.intervals(t)
        z=.5*(iv[2][0]+iv[1][1]);m0=float(m.body_mass[1])
        x=np.array([[z,t,0,0,.12,-5,7680,-9.81*m0,4.,1.],
                    [iv[1][1]+.00045,t,0,0,.12,-5,7680,-2.36,20.,1.]],dtype='<f8')
        a=np.zeros((len(x),72,17));e=ct.create_string_buffer(512)
        if fn(m._address,d._address,os.fsencode(data/'表面/threads_0.50.bin'),len(x),72,x.ctypes.data,a.ctypes.data,e):
            raise RuntimeError(e.value.decode())
        assert np.max(np.abs(a[0,:,6]))<1e-7 and a[0,-1,7]>.01 and a[0,-1,16]==0
        assert a[1,-1,16]>0 and a[:,:,15].max()==0 and a[:,:,12].max()<1e-7
        fit=math.tau*np.polyfit(a[1,38:,3],a[1,38:,2],1)[0]
        assert abs(fit-LEAD)<.0762 and a[1,-1,9]>0.
        print('地面重力下自由转环检具，时长 9.375 ms，独立的轴向与旋转自由度。')
        print('齿隙内旋转 %.3f°，轴向移动 %.5f μm'%(np.rad2deg(a[0,-1,7]),a[0,-1,6]*1000))
        print('加载后旋转 %.3f°，轴向移动 %.3f μm，实算局部导程 %.4f mm/转'%(np.rad2deg(a[1,-1,7]),a[1,-1,6]*1.e3,fit))
if __name__=='__main__':
    portable()
    if '--mujoco' in sys.argv:measure()

