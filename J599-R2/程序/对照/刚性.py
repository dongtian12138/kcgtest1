"""Rejected comparator. Coaxial sleeve, core and cam follower in gravity.
Fixture interfaces accept ONLY forces, moments and optional drive compliance.
The fixture intentionally has no robot controller and no prescribed axial feed.
"""
from j599 import config,data
from j599.gauge import Clearance
from j599.helix import h,P
from j599.ratchet import lift
from dataclasses import dataclass
import math,os,sys,json,hashlib,subprocess as sp,ctypes as ct, tempfile
from pathlib import Path
import numpy as np
import mujoco as mj
S=config['shell'];L=config['ratchet']
G=Clearance()
mat=json.loads((data/'mass.json').read_text())['cad']
src=data/'力学'
columns=['t','D','setback','theta','compression','v','v_gap','omega','v_cam',
    'drive','wave','lip','seal','shield_muN','peak_drive','peak_abs_omega','peak_abs_speed','peak_abs_cam','input_work','thread_gap','n_thread_rows','has_seated']
for prefix in ['normal','moment','peak','overlap_um']:
    columns.extend([prefix+'_'+k for k in ('thread','seat','front','back','cam')])
assert len(columns)==42
fields_input=['body_push_N','sleeve_push_N','applied_Nmm','torsion_Nmm_per_rad','drive_rad','torsion_Nmm_s_per_rad']
@dataclass(frozen=True)
class Setup:
    socket_metal:bool=False
    G_ring:float=1.0           # normalization [MPa], not a material measurement
    G_lip:float=1.0
    mu_thread:float=.12
    mu_bearing:float=.08
    mu_cam:float=.16
    mu_shield:float=.10
    phase:float=0.           # radians
    teeth:int=L['count']
    height:float=L['height']
    broad:float=L['broad_fraction']
    pre:float=.55
    gravity:float=9.81
    tau:float=.0002
    cam_tau:float=.00014
    hysteresis:bool=True
    mesh_deg:float=0.        # 0 = exact coaxial excluded volumes, else triangles
    def values(self):
        if min(self.G_ring,self.G_lip,self.mu_thread,self.mu_bearing,self.mu_cam,self.mu_shield,self.height,self.pre)<0:raise ValueError('negative material or shape value')
        if not (0<self.broad<1 and self.teeth>0 and self.pre+self.height+S['ring_free_travel']<=1.86):raise ValueError('out of calibrated geometry range')
        return np.array([P,h,G.radius,S['shoulder'],S['ring_free_travel'],.5*(L['face_ri']+L['face_ro']),2*math.pi/self.teeth,self.height,self.broad,self.pre,
          self.mu_thread,self.mu_bearing,self.mu_cam,self.mu_shield,self.G_ring,self.G_lip,self.tau,self.cam_tau,.5*(S['nut_lip_r']+S['collar_r'][0]),self.phase,
          config['contact']['count'],float(self.hysteresis)],dtype=np.float64)
def provider():
    # Compile in an isolated directory. An existing workspace shared object is never loaded.
    sdk=Path(mj.__file__).parent;lib=next(sdk.glob('libmujoco.so.*'))
    if not hasattr(provider,'module'):
        with tempfile.TemporaryDirectory(prefix='j599_r2_') as folder:
            out=Path(folder)/'rig.so'
            sp.run(['g++','-std=c++17','-fPIC','-shared','-O3','-ffp-contract=off','-I'+str(src/'mesh'),'-I'+str(sdk/'include'),
                    str(Path(__file__).parent/'刚性.cpp'),str(lib),'-Wl,-rpath,'+str(sdk),'-o',str(out)],check=True)
            provider.module=ct.CDLL(str(out))
        f=provider.module.run_rig
        V,I,A=ct.c_void_p,ct.c_int,ct.c_char_p
        f.argtypes=[V,V,V,V,I,I,I,V,V,V,V,V,V,I,I,V,A,A];f.restype=I
    return provider.module.run_rig
def xml(cfg,dt):
    def body(name,parts):
        w=np.array([mat[k]['mass_g']*r for k,r in parts])
        z=np.array([mat[k]['com_mm'][2]for k,r in parts]);c=w@z/w.sum()
        I=sum(np.diag(mat[k]['I_com_kg_mm2'])*r for k,r in parts)
        I[:2]+=np.sum(w*(z-c)**2)*.001
        return f'<body name="{name}"><inertial pos="0 0 {c:.10g}" mass="{w.sum()*.001:.11g}" diaginertia="{I[0]} {I[1]} {I[2]}"/><geom name="{name}_id"/>'
    return f'''<mujoco model="J599_4DOF_with_rig_cpp">
  <option timestep="{dt:.14g}" gravity="0 0 {-1000.*cfg.gravity:.12g}" cone="elliptic" integrator="implicitfast" solver="Newton" iterations="75" tolerance="1e-11" impratio="30"/>
  <default><geom type="sphere" size="0.01" contype="0" conaffinity="0" rgba="0 0 0 0"/></default>
  <worldbody>
    <geom name="socket_id"/>
    {body('core',[('plug',1.)])}
      <joint name="insertion_mm" type="slide" axis="0 0 -1" frictionloss="1" solreffriction="{cfg.tau} 1" solimpfriction=".9975 .99975 .007"/>
      {body('sleeve',[('ring',1.),('wave',.5)])}
        <joint name="setback_mm" type="slide" axis="0 0 1"/>
        <joint name="clockwise_rad" type="hinge" axis="0 0 -1"/>
        {body('follower',[('drive',1.),('wave',.5)])}
          <joint name="washer_additional_compression_mm" type="slide" axis="0 0 -1"/>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>'''
def start_angle():
    return (S['shoulder']-G.intervals(0)[2][1])/h-2*math.pi*2/3
def initial(cfg,depth=7.1,psi=None,x=.0):
    psi=start_angle()if psi is None else psi
    if not (0<=x<=S['ring_free_travel']) or depth>S['shoulder']+1e-8 or G.signed(depth-x,psi)<-1e-8:
        raise ValueError('interfering start')
    return np.array([depth,x,psi,x+float(lift(psi+cfg.phase,cfg.teeth,cfg.height,cfg.broad))])
def run(inputs,cfg=Setup(),interval=.001,substeps=32,q0=None,v0=None):
    plan=np.ascontiguousarray(inputs,dtype='<f8')
    if plan.ndim!=2 or plan.shape[1]!=6 or len(plan)<2 or not np.isfinite(plan).all():raise ValueError(fields_input)
    dt=interval/substeps
    if not (0<dt<=min(cfg.tau,cfg.cam_tau)/2):raise ValueError('reduce timestep to resolve the contact response')
    m=mj.MjModel.from_xml_string(xml(cfg,dt));d=mj.MjData(m)
    d.qpos[:]=initial(cfg) if q0 is None else q0
    if v0 is not None:d.qvel[:]=v0
    pars=cfg.values()
    tables=[np.ascontiguousarray(np.loadtxt(src/(entry+'.csv'),delimiter=',',skiprows=1),dtype='<f8')for entry in (
      'spring','seal_ring','lip_socket'if cfg.socket_metal else 'lip_empty','shield')]
    dims=np.array([x.shape for x in tables],dtype='<i4')
    planes=np.ascontiguousarray(G.planes,dtype='<f8');rows=len(plan)-1
    a=np.empty((rows,len(columns)),dtype='<f8');msg=ct.create_string_buffer(512)
    mesh=os.fsencode(data/('表面/threads_%.2f.bin'%cfg.mesh_deg))if cfg.mesh_deg else b''
    if mesh and not os.path.isfile(mesh):raise ValueError('missing surface')
    err=provider()(m._address,d._address,pars.ctypes.data,planes.ctypes.data,len(planes),round(G.fixed[0]/P),round(G.fixed[-1]/P),dims.ctypes.data,
                   *[v.ctypes.data for v in tables],plan.ctypes.data,rows,substeps,a.ctypes.data,msg,mesh)
    if err:raise RuntimeError(msg.value.decode())
    if not np.all(np.isfinite(a)):raise RuntimeError('non-finite output')
    return np.rec.fromarrays(a.T,names=columns)
def experiment(duration=4.,interval=.001,stiffness=3500.,damping=10.,travel=6.95,push=3.0):
    """Input waveform for an independent bench. Positive angle from coupling side.
    Forward turn, unload the torsional drive, hold, reverse turn, withdraw. The drive
    is finite stiffness and exerts no force while open. There is no depth command.
    """
    n=round(duration/interval)
    t=np.arange(round((2*duration+1.4)/interval)+1)*interval
    plan=np.zeros((len(t),6));phi=start_angle()
    def ramp(t,d):return np.clip(t/d,0.,1.)
    plan[:,1]=np.interp(t,[0,.1,.23,.65,.8,duration+.65,duration+1.2,2*duration-.4,2*duration+.6,2*duration+.82,2*duration+1.35],[0,push,push,push,0,0,-push*.4,-push*.4,-push*.4,-push,-push])
    # A compliant spindle, disconnected for a finite hold before regrasp.
    grip=np.interp(t,[0,.045,duration+.22,duration+.34,duration+.63,duration+.77,2*duration+1.0,2*duration+1.2],[0,1,1,0,0,1,1,0])
    plan[:,3]=grip*stiffness;plan[:,5]=grip*damping
    end=phi+travel
    plan[:,4]=np.interp(t,[0,.19,duration+.19,duration+.37,duration+.57,duration+.77,2*duration+.77],[phi,phi,end,end,phi+2*math.pi,phi+2*math.pi,phi-.32])
    return t,plan
