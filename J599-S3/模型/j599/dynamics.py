"""Coaxial independent sleeve, core and cam follower in gravity.
Fixture interfaces accept ONLY forces, moments and optional drive compliance.
The fixture intentionally has no robot controller and no prescribed axial feed.
"""
from . import config,data
from .gauge import Clearance
from .helix import h,P
from .ratchet import lift
from dataclasses import dataclass
from functools import lru_cache
import math,json,subprocess as sp,ctypes as ct, tempfile
from pathlib import Path
import numpy as np

S=config['shell'];L=config['ratchet']
G=Clearance()
mat=json.loads((data/'mass.json').read_text())['cad']
src=data/'力学'
columns=['t','D','setback','theta','compression','v','v_gap','omega','v_cam',
    'drive','wave','lip','seal','shield_muN','peak_drive','peak_abs_omega','peak_abs_speed','peak_abs_cam','input_work','thread_gap','n_thread_rows','has_seated']
for prefix in ['normal','moment','peak','overlap_um']:
    columns.extend([prefix+'_'+k for k in ('thread','seat','front','back','cam')])
columns.extend(['splits','iterations','inner_support_N','peak_inner_support_N']);assert len(columns)==46
columns.extend(['pin_normal','pin_elastic','pin_friction','pin_axial','pin_pairs','peak_pin_axial'])
fields_input=['body_push_N','sleeve_push_N','applied_Nmm','torsion_Nmm_per_rad','drive_rad','torsion_Nmm_s_per_rad','axial_damper_Ns_mm']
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
    k_thread:float=80000.  # N/mm, explicit effective compliance, uncalibrated
    k_bearing:float=80000.
    k_stop:float=150000.
    k_cam:float=6000.
    ratio:float=.35
    tangential:float=.35
    k_shield:float=350.
    washer_damping:float=.001
    hysteresis:bool=True
    inner_support:bool=True
    populated:bool=False
    mu_pin:float=config['contact']['leaf_mu']
    k_pin_tangent:float=100.   # N/mm per terminal pair, elastic microslip
    @property
    def build(self):return 'C' if self.populated else ('B' if self.socket_metal else 'A')
    @property
    def variant(self):return config['assemblies'][self.build]['tag']
    @classmethod
    def for_build(cls,code,**settings):
        if code not in config['assemblies']:raise ValueError('use A, B or C')
        return cls(socket_metal=code!='A',populated=code=='C',**settings)
    def values(self):
        if self.populated and not self.socket_metal:raise ValueError('C requires both pin and socket assemblies')
        if not 0.<=self.mu_pin<1. or self.k_pin_tangent<=0:raise ValueError('invalid leaf friction or compliance')
        if min(self.G_ring,self.G_lip,self.mu_thread,self.mu_bearing,self.mu_cam,self.mu_shield,self.height,self.pre)<0:raise ValueError('negative material or shape value')
        if not (0<self.broad<1 and self.teeth>0 and self.pre+self.height+S['ring_free_travel']<=1.86):raise ValueError('outside the reference washer geometry range')
        if min(self.k_thread,self.k_bearing,self.k_stop,self.k_cam,self.k_shield)<=0 or min(self.ratio,self.tangential,self.washer_damping)<0:raise ValueError('invalid compliance')
        rim=json.loads((src/'washer.json').read_text())
        mw=.5*mat['wave']['mass_g']
        return np.array([P,h,G.radius,S['shoulder'],S['ring_free_travel'],.5*(L['face_ri']+L['face_ro']),2*math.pi/self.teeth,self.height,self.broad,self.pre,
          self.mu_thread,self.mu_bearing,self.mu_cam,self.mu_shield,self.G_ring,self.G_lip,rim['k_N_mm'] if self.inner_support else 0.,rim['clearance_mm'],.5*(S['nut_lip_r']+S['collar_r'][0]),self.phase,
          config['contact']['count'],float(self.hysteresis),self.k_thread,self.k_bearing,self.k_stop,self.k_cam,
          self.gravity*1000.,self.washer_damping,self.ratio,self.tangential,self.k_shield,mat['plug_full' if self.populated else 'plug']['mass_g']*1.e-6,(mat['ring']['mass_g']+mw)*1.e-6,
          mat['rotating']['I_com_kg_mm2'][2][2]*.001,(mat['drive']['mass_g']+mw)*1.e-6,config['assemblies'][self.build]['pairs'],self.mu_pin,self.k_pin_tangent],dtype=np.float64)
def provider():
    # Compile in an isolated directory. An existing workspace shared object is never loaded.
    if not hasattr(provider,'module'):
        with tempfile.TemporaryDirectory(prefix='j599_r2_') as folder:
            out=Path(folder)/'rig.so'
            sp.run(['g++','-std=c++17','-fPIC','-shared','-O3','-ffp-contract=off',str(src/'rig.cpp'),'-o',str(out)],check=True)
            provider.module=ct.CDLL(str(out))
        f=provider.module.run_rig
        V,I,A=ct.c_void_p,ct.c_int,ct.c_char_p
        f.argtypes=[V,V,I,I,I,V,V,V,V,V,V,V,I,I,ct.c_double,V,V,V,A,I,V,V];f.restype=I
    return provider.module.run_rig
def start_angle():
    return (S['shoulder']-G.intervals(0)[2][1])/h-2*math.pi*2/3
def initial(cfg,depth=7.1,psi=None,x=.0):
    psi=start_angle()if psi is None else psi
    if not (0<=x<=S['ring_free_travel']) or depth>S['shoulder']+1e-8 or G.signed(depth-x,psi)<-1e-8:
        raise ValueError('interfering start')
    return np.array([depth,x,psi,x+float(lift(psi+cfg.phase,cfg.teeth,cfg.height,cfg.broad))])
@lru_cache(maxsize=3)
def _tables(variant):
    tables=[]
    for entry,ncol in (('spring',10),('seal_ring',5),('lip_'+variant,5),('shield',4),('pin',8)):
        a=np.ascontiguousarray(np.loadtxt(src/(entry+'.csv'),delimiter=',',skiprows=1),dtype='<f8')
        if a.ndim!=2 or len(a)<2 or a.shape[1]!=ncol or not (np.isfinite(a).all() and np.all(np.diff(a[:,0])>0)):
            raise ValueError('bad material table '+entry)
        a.setflags(write=False)
        tables.append(a)
    return tables

def _advance(inputs,cfg,interval,substeps,q0,v0,until_clear,memory):
    plan=np.ascontiguousarray(inputs,dtype='<f8')
    if plan.ndim!=2 or plan.shape[1] not in (6,7) or len(plan)<2 or not np.isfinite(plan).all():raise ValueError(fields_input)
    if plan.shape[1]==6:plan=np.c_[plan,np.zeros(len(plan))]
    if np.min(plan[:,[3,5,6]])<0:raise ValueError('negative input compliance/damping')
    done=ct.c_int(0)
    if not isinstance(substeps,(int,np.integer)) or substeps<=0:raise ValueError("positive integer substeps")
    dt=interval/substeps
    if not (0<dt and substeps>=1 and np.isfinite(dt)):raise ValueError('bad time step')
    q0=np.ascontiguousarray(initial(cfg) if q0 is None else q0,dtype='<f8')
    v0=np.ascontiguousarray(np.zeros(4) if v0 is None else v0,dtype='<f8')
    if q0.shape!=(4,)or v0.shape!=(4,)or not np.isfinite(q0+v0).all():raise ValueError('bad initial state')
    pars=cfg.values()
    if not np.isfinite(pars).all() or len(pars)!=38:raise ValueError('invalid setup')
    tables=_tables(cfg.variant)
    dims=np.array([x.shape for x in tables],dtype='<i4')
    planes=np.ascontiguousarray(G.planes,dtype='<f8');rows=len(plan)-1
    a=np.empty((rows,len(columns)),dtype='<f8');msg=ct.create_string_buffer(512)
    err=provider()(pars.ctypes.data,planes.ctypes.data,len(planes),round(G.fixed[0]/P),round(G.fixed[-1]/P),dims.ctypes.data,
                   *[v.ctypes.data for v in tables],plan.ctypes.data,rows,substeps,interval,q0.ctypes.data,v0.ctypes.data,a.ctypes.data,msg,int(until_clear),ct.byref(done),memory.ctypes.data)
    if err:raise RuntimeError(msg.value.decode())
    a=a[:done.value]
    if not np.all(np.isfinite(a)):raise RuntimeError('non-finite output')
    return np.rec.fromarrays(a.T,names=columns)
def run(inputs,cfg=Setup(),interval=.001,substeps=64,q0=None,v0=None,until_clear=True):
    """Integrate a batch of actuator boundary samples, with linear ramps between rows."""
    return _advance(inputs,cfg,interval,substeps,q0,v0,until_clear,np.zeros(18,dtype='<f8'))

class Rig:
    """Persistent passive connector. Preserve all internal coordinates, deformations
    and tangential preslip between control ticks. No synthetic command input by default.
    """
    def __init__(self,cfg=Setup(),q0=None,v0=None,interval=.001,substeps=64):
        self.cfg=cfg;self.interval=interval;self.substeps=substeps
        self.memory=np.zeros(18,dtype='<f8');self.t=0.
        self.q=initial(cfg)if q0 is None else np.array(q0,float,copy=True)
        self.v=np.zeros(4) if v0 is None else np.array(v0,float,copy=True)
    def advance(self,inputs):
        """Boundaries shared by adjacent calls must be repeated. Never truncates on exit."""
        r=_advance(inputs,self.cfg,self.interval,self.substeps,self.q,self.v,False,self.memory)
        r.t[:]+=self.t;self.t+=len(r)*self.interval
        self.q=np.array([r[f][-1] for f in columns[1:5]])
        self.v=np.array([r[f][-1] for f in columns[5:9]])
        return r
    def step(self,core_N=0.,sleeve_N=0.,torque_Nmm=0.,drive_k=0.,angle_rad=0.,drive_damping=0.,axial_damping=0.):
        """A constant external input for one tick. No axial motion prescribed."""
        u=[core_N,sleeve_N,torque_Nmm,drive_k,angle_rad,drive_damping,axial_damping]
        return self.advance([u,u])[0]

def experiment(duration=4.,interval=.001,stiffness=3500.,damping=10.,travel=6.95,push=3.0,axial_damper=.075):
    """Input waveform for an independent bench. Positive angle from coupling side.
    Forward turn, unload the torsional drive, hold, reverse turn, withdraw. The drive
    is finite stiffness and exerts no force while open. There is no depth command.
    """
    t=np.arange(round((2*duration+1.4)/interval)+1)*interval
    plan=np.zeros((len(t),6));phi=start_angle()
    plan[:,1]=np.interp(t,[0,.1,.23,.65,.8,duration+.65,duration+1.2,2*duration-.4,2*duration+.6,2*duration+.82,2*duration+1.35],[0,push,push,push,0,0,-push*.4,-push*.4,-push*.4,-push,-push])
    # A compliant spindle, disconnected for a finite hold before regrasp.
    grip=np.interp(t,[0,.045,duration+.22,duration+.34,duration+.63,duration+.77,2*duration+1.0,2*duration+1.2],[0,1,1,0,0,1,1,0])
    plan[:,3]=grip*stiffness;plan[:,5]=grip*damping
    end=phi+travel
    plan[:,4]=np.interp(t,[0,.19,duration+.19,duration+.37,duration+.57,duration+.77,2*duration+.77],[phi,phi,end,end,phi+2*math.pi,phi+2*math.pi,phi-.32])
    # The axial dashpot belongs to the external drive. It is disconnected during
    # the released hold. It has zero static force, and it prescribes no trajectory.
    dash=np.interp(t,[0,duration+.22,duration+.34,duration+.63,duration+.77],[1.,1.,0.,0.,1.])
    return t,np.c_[plan,dash*axial_damper]
