"""A ring, an external thread and an axial/torque load only. No plug body or target helical law."""
from 基线检具 import *
from j599.helix import h,LEAD
from j599.gauge import Clearance
import json,math
mass=json.loads((data/'mass.json').read_text())['cad']['rotating']
def build():
 I=np.diag(mass['I_com_kg_mm2'])
 xml=f'''<mujoco model="free_ring">
 <option gravity="0 0 -9810" cone="elliptic" integrator="implicitfast" solver="Newton" iterations="90" tolerance="1e-12" impratio="50"/>
 <worldbody>
   <geom name="fixed_surface" type="sphere" contype="0" conaffinity="0" size="1"/>
   <body name="ring">
     <inertial pos="0 0 {mass['com_mm'][2]}" mass="{mass['mass_g']*.001:.16g}" diaginertia="{I[0]} {I[1]} {I[2]}"/>
     <joint name="depth" type="slide" axis="0 0 -1"/>
     <joint name="clockwise" type="hinge" axis="0 0 -1"/>
     <geom type="sphere" name="moving_surface" contype="0" conaffinity="0" size="1"/>
   </body>
 </worldbody>
</mujoco>'''
 (dst/'独立旋转检具.xml').write_text(xml)
 return mj.MjModel.from_xml_string(xml)
cols='case t D_mm theta depth_speed_mm_s spin_rad_s travel_mm turned_rad work_Nmm loss_Nmm max_um peak_N momentum_error_Ns angular_error_Nmms n misses crossings'.split()
def run(lib,rows,steps,step=.50):
 m=build();d=mj.MjData(m);f=ct.CDLL(str(lib)).passive
 P,S,I=ct.c_void_p,ct.c_char_p,ct.c_int;f.argtypes=[P,P,S,I,I,P,P,S];f.restype=I
 p=np.ascontiguousarray(rows,dtype='<f8')
 a=np.empty((len(p)*steps,len(cols)),dtype='<f8');e=ct.create_string_buffer(512)
 path=data/('表面/threads_%.2f.bin'%step)
 start=time.time();err=f(m._address,d._address,os.fsencode(path),len(p),steps,p.ctypes.data,a.ctypes.data,e)
 if err:raise RuntimeError(e.value.decode())
 print('elapsed',time.time()-start,flush=True)
 return pd.DataFrame(a,columns=cols)
def main():
 lib=compile_lib('passive',root/'程序/两自由度.cpp')
 g=Clearance()
 # The fixture starts near either opposing flank; nothing is kinematically coupled.
 psi=math.radians(17.938)
 low,high=g.intervals(psi)[2][0],g.intervals(psi)[1][1]
 hz=7680;steps=72
 desc=['free_forward','self_lock','free_reverse','overcome_friction','stalled','inside_backlash']
 plan=[[low-.00045,psi,0.,0.,1.e-5,-5,hz,2.,0.,1.],
       [low-.00045,psi,0.,0.,.12,-5,hz,2.,0.,1.],
       [high+.00045,psi,0.,0.,1.e-5,-5,hz,-2.36,0.,1.],
       [high+.00045,psi,0.,0.,.12,-5,hz,-2.36,20.,1.],
       [high+.00045,psi,0.,0.,.12,-5,hz,-2.36,5.,1.],
       [.5*(low+high),psi,0.,0.,.12,-5,hz,-9.81*mass['mass_g']*.001,4.,1.]]
 if 'small' in sys.argv:steps=12;plan=plan[:1]
 info=[]
 for grid in ([.50,.25] if 'fine' in sys.argv else [.50]):
    a=run(lib,plan,steps,grid)
    for i,q in enumerate(plan):
       b=a[a.case==i];last=b.iloc[-1]
       # Estimate lead from the observed print samples after initial impact.
       late=b[b.t>last.t*.52]
       lead=2*math.pi*(late.D_mm.iloc[-1]-late.D_mm.iloc[0])/(late.theta.iloc[-1]-late.theta.iloc[0]) if abs(late.theta.iloc[-1]-late.theta.iloc[0])>1e-4 else None
       s=dict(case=desc[i],input=q,turned_deg=math.degrees(last.turned_rad),advance_um=last.travel_mm*1000,
           observed_lead_mm=lead,loss_Nmm=last.loss_Nmm,peak_N=last.peak_N,depth_um=last.max_um,substeps=last.n,
           momentum_Ns=last.momentum_error_Ns,moment_Nmms=last.angular_error_Nmms,missing=last.misses,intersections=last.crossings)
       print(desc[i],[round(s[k],6) for k in ['turned_deg','advance_um','depth_um','loss_Nmm','moment_Nmms','substeps']],lead,flush=True);info.append(s)
    if 'small' not in sys.argv:
       a.to_csv(dst/('转环_%.2f.csv'%grid),index=False,encoding='utf-8-sig')
       (dst/('转环_%.2f.json'%grid)).write_text(json.dumps(info,indent=2))
    assert a.misses.sum()==0 and np.max(a.momentum_error_Ns)<1e-8 and np.max(a.angular_error_Nmms)<1e-7
if __name__=='__main__':main()

