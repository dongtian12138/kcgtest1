"""Passive independent D, sleeve setback and rotation for a coaxial bench.
All forces in N. Moments N mm. Axisymmetric metal pairs assume registration.
"""
from dataclasses import dataclass
from functools import lru_cache
from . import config,data
from .helix import P,h
from .gauge import Clearance
import ctypes as ct,tempfile,math,json,subprocess as sp
import numpy as np
from pathlib import Path
G=Clearance();S=config['shell'];L=config['ratchet']
src=data/'力学';m=json.loads((data/'mass.json').read_text())['cad']
fields_input=['body_push_N','sleeve_push_N','applied_Nmm','torsion_Nmm_per_rad','drive_rad','torsion_Nmm_s_per_rad','axial_damper_Ns_mm']
columns=('t D setback theta v v_gap omega drive normal_thread normal_seat normal_front normal_back lip seal pin_normal pin_axial shield_normal clutch_moment moment_thread opening_a opening_b load_a load_b peak_drive peak_thread peak_seat peak_bearing peak_pin_axial peak_clutch peak_abs_omega peak_abs_speed peak_abs_sleeve thread_gap input_work splits iterations pin_pairs has_seated').split()
assert len(columns)==38
@dataclass(frozen=True)
class Setup:
    mu_thread:float=.12
    mu_bearing:float=.08
    mu_shield:float=.10
    mu_pin:float=config['contact']['leaf_mu']
    G_ring:float=1.
    G_lip:float=1.
    k_thread:float=80000.
    k_bearing:float=80000.
    k_stop:float=150000.
    k_clutch:float=72000.
    k_shield:float=350.
    k_pin:float=100.
    ratio:float=.35
    tangential:float=.35
    phase:float=0.
    gravity:float=9.81
    load_scale:float=1.
    lock_file:str='ratchet'
    def values(self):
        if min(self.mu_thread,self.mu_bearing,self.mu_pin,self.mu_shield,self.G_ring,self.G_lip,self.tangential,self.ratio,self.load_scale)<0 or self.mu_pin>=1:raise ValueError('material')
        if min(self.k_thread,self.k_bearing,self.k_stop,self.k_clutch,self.k_shield,self.k_pin)<=0:raise ValueError('stiffness')
        period=tables(self.lock_file)[0][-1,0]
        if not .03<period<.5:raise ValueError('period')
        p=np.array([P,h,G.radius,S['shoulder'],S['ring_free_travel'],L['collar_radius'],period,self.phase,self.mu_thread,self.mu_bearing,
         self.mu_shield,self.mu_pin,self.G_ring,self.G_lip,self.k_thread,self.k_bearing,self.k_stop,self.k_clutch,self.k_shield,self.k_pin,self.ratio,self.tangential,
         self.gravity*1000.,m['plug']['mass_g']*1.e-6,m['ring']['mass_g']*1.e-6,m['ring']['I_com_kg_mm2'][2][2]*1.e-3,self.load_scale],dtype='<f8')
        if not np.isfinite(p).all():raise ValueError('finite setup')
        return p
@lru_cache(None)
def tables(lock):
    out=[]
    if lock not in ('ratchet','roller','same_phase','m2_pitch'):raise ValueError('unknown lock profile')
    for name,count in [(lock,12),('seal_ring',5),('lip_populated',5),('shield',4),('pin',8)]:
        a=np.ascontiguousarray(np.loadtxt(src/(name+'.csv'),delimiter=',',skiprows=1),dtype='<f8')
        if a.ndim!=2 or a.shape[1]!=count or len(a)<2 or not(np.isfinite(a).all()and (np.diff(a[:,0])>0).all()):raise ValueError(name)
        a.setflags(write=False);out.append(a)
    return out
def provider():
    if not hasattr(provider,'lib'):
        with tempfile.TemporaryDirectory(prefix='te_d38999_m3_')as fold:
            lib=Path(fold)/'contact.so'
            sp.run(['g++','-O3','-fPIC','-std=c++17','-shared','-ffp-contract=off',str(src/'rig.cpp'),'-o',str(lib)],check=True)
            provider.lib=ct.CDLL(str(lib))
        V,I,D=ct.c_void_p,ct.c_int,ct.c_double
        f=provider.lib.advance
        f.argtypes=[V,V,V,I,I,I,V,V,V,V,V,V,V,V,I,D,I,I,ct.c_char_p];f.restype=I
    return provider.lib.advance
def start_angle():return (S['shoulder']-G.intervals(0)[2][1])/h-2*math.pi*2/3
def initial(depth=7.1,psi=None,x=0.):
    psi=start_angle() if psi is None else psi
    if x<0 or x>S['ring_free_travel'] or depth>S['shoulder'] or G.signed(depth-x,psi)<-1.e-8:raise ValueError('interfering start')
    return np.array([depth,x,psi])
class Rig:
    def __init__(self,cfg=Setup(),q0=None,v0=None,interval=.001,substeps=64):
        self.dt=float(interval);self.n=int(substeps)
        if self.n!=substeps or self.n<1 or self.dt<=0 or not math.isfinite(self.dt):raise ValueError('time resolution')
        self.state=np.zeros(15,dtype='<f8')
        q=initial()if q0 is None else q0;v=np.zeros(3) if v0 is None else v0
        for k,t in [(0,q),(3,v)]:
            if np.shape(t)!=(3,) or not np.isfinite(t).all():raise ValueError('bad initial condition')
            self.state[k:k+3]=[t[0],t[0]-t[1],t[2]]
        self.cfg=cfg;self.pars=cfg.values()
        self.tables=tables(cfg.lock_file);self.counts=np.array([len(a)for a in self.tables],dtype='<i4')
        self.obstacle=np.ascontiguousarray(G.planes,dtype='<f8')
    @property
    def q(self):
        D,U,t=self.state[:3];return np.array([D,D-U,t])
    def advance(self,inputs,until_clear=False):
        u=np.ascontiguousarray(inputs,dtype='<f8')
        if u.ndim!=2 or u.shape[1]!=7 or len(u)<2 or not np.isfinite(u).all() or np.min(u[:,[3,5,6]])<0:raise ValueError(fields_input)
        r=np.empty((len(u)-1,len(columns)),dtype='<f8');msg=ct.create_string_buffer(512)
        n=provider()(self.state.ctypes.data,self.pars.ctypes.data,self.obstacle.ctypes.data,len(self.obstacle),round(G.fixed[0]/P),round(G.fixed[-1]/P),self.counts.ctypes.data,
                     *[a.ctypes.data for a in self.tables],u.ctypes.data,r.ctypes.data,len(r),self.dt,self.n,int(until_clear),msg)
        if n<0:raise RuntimeError(msg.value.decode())
        if not np.isfinite(r[:n]).all():raise RuntimeError('non-finite result')
        return np.rec.fromarrays(r[:n].T,names=columns)
    def step(self,core_N=0.,sleeve_N=0.,torque_Nmm=0.,drive_k=0.,angle_rad=0.,drive_damping=0.,axial_damping=0.):
        u=[core_N,sleeve_N,torque_Nmm,drive_k,angle_rad,drive_damping,axial_damping]
        return self.advance([u,u])[0]
def run(inputs,cfg=Setup(),interval=.001,substeps=64,q0=None,v0=None,until_clear=True):
    return Rig(cfg,q0,v0,interval,substeps).advance(inputs,until_clear)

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
