"""Check integrator effects independently of geometry. Use the same 34.911 g reference for A/B."""
from 基线检具 import *
from j599.gauge import Clearance
import json
names='pose phase_deg x_mm onset_mm hz speed_mm_s time_const_ms n invalid no_contact touch crossing max_um max_N impulse_mNs momentum_mNs diff_mNs rebound_mm_s end_speed_mm_s final_depth_mm refine margin_mm start_gap_mm work_uJ peak_axial_N peak_us first_us early_um preload_mNs time_s'.split()
def sweep(lib,path,poses,plan,mass=.03491105139255524):
 m=mj.MjModel.from_xml_string(single_axis_mass(mass));d=mj.MjData(m)
 f=ct.CDLL(str(lib)).impact_clock;P,S,I=ct.c_void_p,ct.c_char_p,ct.c_int;f.argtypes=[P,P,S,I,I,P,P,P,S];f.restype=I
 p=np.array(poses,dtype='<f8');q=np.array(plan,dtype='<f8')
 r=np.zeros((len(p)*len(q),len(names)));e=ct.create_string_buffer(512);start=time.time()
 code=f(m._address,d._address,os.fsencode(path),len(p),len(q),p.ctypes.data,q.ctypes.data,r.ctypes.data,e)
 if code:raise RuntimeError(e.value.decode())
 print('seconds',round(time.time()-start,3),flush=True)
 return pd.DataFrame(r,columns=names)
def group(a):
 return a.groupby(['margin_mm','refine','hz']).agg(n=('pose','count'),invalid=('invalid','sum'),no_contact=('no_contact','sum'),max_um=('max_um','max'),max_N=('max_N','max'),err_mNs=('diff_mNs','max'),max_signed_work_uJ=('work_uJ','max'),early_um=('early_um','max'),steps=('n','mean'))
def main():
 lib=compile_lib('clock',root/'程序/单轴步长.cpp')
 path=data/'表面/threads_0.50.bin'
 poses=[[180.+tilt,-tilt/2,j*15.+3.75,x,-x*.5] for j in range(8) for tilt,x in [(0.,0.),(.30,.08)]]
 if 'small' in sys.argv:poses=poses[:2]
 nsteps=[(0,7680),(0,15360),(0,30720),(8,7680),(16,7680),(32,7680),(32,15360),(32,30720),(64,7680),(128,7680)]
 plans=[[hz,speed,.0004,n,margin,.010] for speed in [5.,30.,60.] for margin in [.002,0.] for n,hz in nsteps if margin==0. or n in (0,32)]
 a=sweep(lib,path,poses,plans)
 name='试算' if len(poses)<16 else '收敛'
 a.to_csv(dst/(name+'.csv'),index=False,encoding='utf-8-sig')
 b=group(a);b.to_csv(dst/(name+'汇总.csv'),encoding='utf-8-sig')
 print(b.round(5).to_string(),flush=True)
 assert not a.invalid.sum() and not a.no_contact.sum() and a.diff_mNs.max()<1e-7 and a.work_uJ.max()<1e-6
 assert abs(a.time_s-1/128).max()<1e-10
if __name__=='__main__':main()
