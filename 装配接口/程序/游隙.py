"""Uncommanded release of a captive ring in free fall, with a disjoint stock manipulator."""
from pathlib import Path
import sys,numpy as np,subprocess as sp,tempfile,ctypes as ct,json
import mujoco as mj
asset=Path(sys.argv[1]);sdk=Path(mj.__file__).parent
with tempfile.TemporaryDirectory()as q:
 l=Path(q)/'test.so'
 sp.run(['g++','-std=c++17','-O3','-fPIC','-shared',str(Path(__file__).with_suffix('.cpp')),'-I'+str(asset/'physics'),'-I'+str(asset/'control'),'-I'+str(sdk/'include'),str(sdk/'libmujoco.so.3.3.7'),'-Wl,-rpath,'+str(sdk),'-o',str(l)],check=True)
 lib=ct.CDLL(str(l))
 go=lib.settle;go.restype=ct.c_int;go.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_char_p]
m=mj.MjModel.from_xml_path(str(asset/'data/grasp.xml'))
tag=json.loads((asset/'model_provenance.json').read_text())['target']
def run(hz,s,theta):
 d=mj.MjData(m);m.opt.timestep=1./hz;n=int(.025*hz)
 a=np.full((n,9),np.nan);msg=ct.create_string_buffer(256)
 d.qpos[-9:-6]=[-1100.,-1000.,1500.]
 d.qpos[-6:-2]=[1.,0.,0.,0.];d.qpos[-2:]=[s,theta]
 cnt=go(m._address,d._address,n,a.ctypes.data,msg)
 g=a[:cnt]
 print(tag,hz,s,theta,'n',cnt,round(d.qpos[-2],5),'pMinMax & F',np.round([g[:,1].min(),g[:,1].max(),g[:,5].max(),g[:,6].max(),g[:,4].max()],4),msg.value.decode(),flush=True)
 if len(sys.argv)>2:
    dst=Path(sys.argv[2]);dst.mkdir(exist_ok=True)
    np.savetxt(dst/(tag+'_'+str((s,theta,hz))+'.csv'),a,delimiter=',',header='t,play,angle,vel,omega,inside_N,thrust_N,quasistatic_N,clutch_Nmm',comments='')
for s in [0.,.5,-.35]:
 for theta in [0.,.04,.08]:
    for hz in (1920,3840,7680,15360,30720):run(hz,s,theta)
