"""One freely rebounding ring in gravity. No arm, controller, grasp or insertion trajectory."""
from pathlib import Path
import os,sys,ctypes as ct,subprocess as sp,time
import numpy as np, pandas as pd, mujoco as mj
from j599 import data
root=data.parent
src=data/'力学/mesh'
dst=root/'验证/力学'
sdk=Path(mj.__file__).resolve().parent
def compile_lib(name,cpp,folder=src):
 lib=root/'构建'/(name+'.so')
 lib.parent.mkdir(exist_ok=True)
 so=next(sdk.glob('libmujoco.so.*'))
 sp.run(['g++','-std=c++17','-fPIC','-shared','-O3','-ffp-contract=off','-I'+str(folder),'-I'+str(sdk/'include'),str(cpp),str(so),'-Wl,-rpath,'+str(sdk),'-o',str(lib)],check=True)
 return lib
def single_axis_mass(mass):
 return f'''<mujoco model="ring_normal_only">
<option gravity="0 0 -9810" cone="elliptic" integrator="implicitfast" iterations="40" solver="Newton" tolerance="1e-10" impratio="10"/>
<worldbody>
 <geom type="sphere" size="1" contype="0" conaffinity="0"/>
 <body name="ring"><inertial pos="0 0 0" mass="{mass:.17g}" diaginertia="1 1 1"/>
 <joint type="slide" axis="0 0 1"/><geom type="sphere" size="1" contype="0" conaffinity="0"/></body>
</worldbody></mujoco>'''
def probe(asset,name,mass=None,short=False):
 if mass is None:
    import json
    mass=json.loads((data/'mass.json').read_text())['cad']['rotating']['mass_g']*.001
 lib=compile_lib('baseline',root/'程序/单轴基线.cpp')
 fixture=single_axis_mass(mass)
 (dst/('单轴夹具_'+name+'.xml')).write_text(fixture)
 m=mj.MjModel.from_xml_string(fixture);d=mj.MjData(m)
 f=ct.CDLL(str(lib)).impact;P,S,I=ct.c_void_p,ct.c_char_p,ct.c_int;f.argtypes=[P,P,S,I,I,P,P,P,S];f.restype=I
 p=np.array([[180.+tilt,-tilt/2,j*15.+3.75,x,-x*.5] for j in range(8)for tilt,x in [(0.,0.),(.30,.08)]],dtype='<f8')
 q=np.array([[hz,speed,.0004]for speed in [5.,30.,60.] for hz in [7680,15360,30720]],dtype='<f8')
 if short:p=p[:2];q=q[-3:]
 r=np.zeros((len(p)*len(q),20));e=ct.create_string_buffer(512);start=time.time()
 code=f(m._address,d._address,os.fsencode(asset),len(p),len(q),p.ctypes.data,q.ctypes.data,r.ctypes.data,e)
 if code:raise RuntimeError(e.value.decode())
 a=pd.DataFrame(r,columns='pose phase_deg x_mm onset_mm hz speed_mm_s time_const_ms n invalid no_contact touch crossing max_um max_N impulse_mNs momentum_mNs diff_mNs rebound_mm_s end_speed_mm_s final_depth_mm'.split())
 a.to_csv(dst/('单轴原求解_'+name+'.csv'),index=False,encoding='utf-8-sig')
 b=a.groupby(['hz','time_const_ms']).agg(n=('pose','count'),rejected=('invalid','sum'),no_contact=('no_contact','sum'),max_um=('max_um','max'),max_N=('max_N','max'),momentum_difference=('diff_mNs','max'),median_impulse=('impulse_mNs','median'))
 print(name,time.time()-start,b.to_string(),flush=True)
 b.to_csv(dst/('单轴原求解汇总_'+name+'.csv'),encoding='utf-8-sig')
 return a
if __name__=='__main__':probe(data/'表面'/('threads_'+sys.argv[1]+'.bin'),sys.argv[1],short=len(sys.argv)>2)
