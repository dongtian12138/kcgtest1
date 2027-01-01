"""苏州闽航 J599 同轴接触台架。D、S、θ 独立求解，x=D−S。
外部接口用 mm、N、N mm、rad、s。q=[D,x,θ]，v=[Ḋ,ẋ,ω]。
角度沿电缆端观察的顺时针为正。输入是力、扭矩和有限刚度外驱动，
没有轴向轨迹、事件角、抓取策略或指定运动速度。
"""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import ctypes as ct
import json
import math
import subprocess
import tempfile
import numpy as np

from . import config, data
from .gauge import Clearance
from .helix import h, P
from .ratchet import lift, phase0

S = config['shell']
L = config['ratchet']
M = config['mechanics']
G = Clearance()
mat = json.loads((data / 'mass.json').read_text(encoding='utf-8'))['cad']
src = data / '力学'
front_r = S['nut_lip_r'], S['collar_r'][0]
front_radius = 2/3 * (front_r[1]**3-front_r[0]**3) / (front_r[1]**2-front_r[0]**2)
fields_input = ['body_push_N','sleeve_push_N','applied_Nmm','torsion_Nmm_per_rad',
                'drive_rad','torsion_Nmm_s_per_rad','axial_damper_Ns_mm']
columns = ['t','D','setback','theta','v','v_gap','omega','S','v_S','detent_mm',
           'drive','lip','seal','shield_muN','shield_ramp','shield_drag',
           'peak_drive','peak_abs_omega','peak_abs_speed','peak_abs_v_S','input_work',
           'thread_gap','n_thread_rows','has_seated']
for prefix in ['normal','moment','peak','overlap_um','peak_moment']:
    columns += [prefix+'_'+k for k in ('thread','seat','front','back','cam')]
columns += ['splits','iterations','body_support_N','pin_normal','pin_elastic','pin_friction',
            'pin_axial','pin_pairs','peak_pin_axial','back_axial_N','front_axial_N',
            'balance_residual_N','balance_residual_Nmm','contact_work_mJ','contact_U_mJ',
            'contact_loss_mJ','max_created_mJ','rear_U_mJ','rear_work_mJ','rear_loss_mJ',
            'rear_max_created_mJ','kinetic_mJ','inertial_loss_mJ','gravity_work_mJ',
            'table_work_mJ','energy_error_mJ','min_lip_N','max_lip_N','min_seat_N',
            'min_thread_N','peak_net_sleeve_N','min_mu_margin_N','split_depth',
            'moment_ramp_Nmm','moment_ramp_friction_Nmm','moment_pad_Nmm',
            'normal_loss_mJ','shear_loss_mJ','normal_max_created_mJ','shear_max_created_mJ']
# End state plus true internal substep readings. The four reaction channels on the
# back contain the ramp. Do not sum back + cam again when computing total torque.
native_columns = ['omega','theta','drive','D','S','thread','seat','front','back',
                  'cam','moment_back','lip','moment_thread','back_axial_N']
N_MEMORY = 16


@dataclass(frozen=True)
class Setup:
    socket_metal: bool = False
    populated: bool = False
    clamped_body: bool = False
    mated: bool = True           # fixture switch: remove all receptacle geometry when False
    gravity: float = 9.81        # m/s² along positive D, zero for a horizontal fixture
    G_lip: float = M['G_lip']
    G_ring: float = M['G_ring']
    hysteresis: bool = True
    mu_thread: float = M['mu_thread']
    mu_bearing: float = M['mu_bearing']
    mu_cam: float = M['mu_cam']
    mu_shield: float = M['mu_shield']
    mu_pin: float = M['mu_pin']
    phase: float = phase0
    teeth: int = L['count']
    height: float = L['height']
    half_width_deg: float = L['half_width_deg']
    crest_half_deg: float = L.get('crest_half_deg',0.)
    crown_blend_deg: float = L.get('crown_blend_deg',0.)
    play: float = S['ring_free_travel']
    rounding_deg: float = 0.
    front_detent: bool = False   # ablation only
    k_thread: float = M['k_thread']
    k_bearing: float = M['k_bearing']
    k_stop: float = M['k_stop']
    k_cam: float = M['k_cam']
    ratio: float = M['ratio']
    tangential: float = M['tangential']
    k_shield: float = M['k_shield']
    k_pin_tangent: float = M['k_pin_tangent']
    leaf_t: float = config['contact']['leaf_t']
    shield_table: str = 'shield'
    shield_cone: bool = True      # one effective contact slope, both sliding directions
    # Optional mass sensitivity (core g, sleeve g, sleeve polar inertia kg mm²).
    mass_override: tuple[float,float,float] | None = None
    drive_limit_Nm: float | None = None   # external positive torque limit
    lip_mode: str = 'raw'        # optional sensitivity suppresses tensile branch only

    @property
    def build(self):
        return 'C' if self.populated else ('B' if self.socket_metal else 'A')

    @property
    def variant(self):
        return config['assemblies'][self.build]['tag']

    @classmethod
    def for_build(cls, code, **settings):
        if code not in ('A','B','C'):
            raise ValueError('use A, B or C')
        return cls(socket_metal=code!='A', populated=code=='C', **settings)

    @property
    def pin_table(self):
        return {0.12:'pin', 0.14:'pin_140', 0.15:'pin_150'}[self.leaf_t]

    def values(self):
        if self.populated and not self.socket_metal:
            raise ValueError('C requires both pin and socket assemblies')
        if min(self.k_thread,self.k_bearing,self.k_stop,self.k_cam,self.k_shield,self.k_pin_tangent) <= 0:
            raise ValueError('nonpositive stiffness')
        if min(self.mu_thread,self.mu_bearing,self.mu_cam,self.mu_shield,self.mu_pin,
               self.G_lip,self.G_ring,self.ratio,self.tangential,self.height,self.rounding_deg,self.crest_half_deg,self.crown_blend_deg) < 0:
            raise ValueError('negative material or shape parameter')
        if self.leaf_t not in (.12,.14,.15) or self.shield_table not in (
                'shield','shield_s4','shield_reduced','shield_10505_107_moving',
                'shield_09800_107_moving','shield_09450_100_moving','shield_09450_115_moving'):
            raise ValueError('unknown contact table')
        if self.drive_limit_Nm is not None and self.drive_limit_Nm < 0:
            raise ValueError('negative positive-direction torque cap')
        if self.lip_mode not in ('raw','no_tension') or self.mu_pin >= 1:
            raise ValueError('lip or pin model')
        if self.teeth <= 0 or int(self.teeth) != self.teeth or self.height >= self.play:
            raise ValueError('invalid lobe count or travel')
        if not self.crest_half_deg+self.rounding_deg+self.crown_blend_deg < self.half_width_deg < 180/self.teeth-self.rounding_deg:
            raise ValueError('invalid angular dimensions')
        if L['pre'] != 0:
            raise ValueError('S5 direct thrust contacts have zero preload')
        v = np.array([
            P,h,G.radius,S['shoulder'],self.play,L['radius'],math.tau/self.teeth,
            self.height,math.radians(self.half_width_deg),math.radians(self.rounding_deg),
            self.mu_thread,self.mu_bearing,self.mu_cam,self.mu_shield,self.G_ring,self.G_lip,
            self.front_detent,self.clamped_body,front_radius,self.phase,
            config['contact']['count'],self.hysteresis,
            self.k_thread,self.k_bearing,self.k_stop,self.k_cam,self.gravity*1000.,self.mated,
            self.ratio,self.tangential,self.k_shield,
            mat['plug_full' if self.populated else 'plug']['mass_g']*1e-6,
            mat['ring']['mass_g']*1e-6,mat['ring']['I_com_kg_mm2'][2][2]*1e-3,
            self.lip_mode=='no_tension',config['assemblies'][self.build]['pairs'],
            self.mu_pin,self.k_pin_tangent,config['contact']['leaf_mu'],self.shield_cone,
            -1. if self.drive_limit_Nm is None else self.drive_limit_Nm*1000.,
            math.radians(self.crest_half_deg),math.radians(self.crown_blend_deg)], dtype=np.float64)
        if self.mass_override is not None:
            if len(self.mass_override)!=3:
                raise ValueError('expected core mass, sleeve mass and polar inertia')
            v[31:34] = np.asarray(self.mass_override)*np.array([1e-6,1e-6,1e-3])
        if not np.isfinite(v).all() or np.any(v[31:34]<=0):
            raise ValueError('invalid parameters or mass')
        return v


def start_angle():
    """S4 同一起点。其余两个螺纹入口整体转 ±120°，不改变防松相位。"""
    return (S['shoulder']-G.intervals(0)[2][1])/h-2*math.pi*2/3


def initial(cfg=Setup(), depth=7.1, psi=None, x=0.):
    psi = start_angle() if psi is None else psi
    y = float(lift(psi,cfg.teeth,cfg.height,cfg.half_width_deg,cfg.phase,cfg.rounding_deg,cfg.crest_half_deg,cfg.crown_blend_deg))
    lo, hi = (y,cfg.play) if cfg.front_detent else (0.,cfg.play-y)
    if not lo-1e-10 <= x <= hi+1e-10:
        raise ValueError('thrust faces intersect at initial phase')
    if cfg.mated and (depth>S['shoulder']+1e-8 or G.signed(depth-x,psi)<-1e-8):
        raise ValueError('initial contact interference')
    return np.array([depth,x,psi],float)


@lru_cache(maxsize=18)
def _tables(variant, shield, pin):
    tables = []
    for entry,ncol in (('seal_ring',5),('lip_'+variant,5),(shield,4),(pin,8)):
        a = np.ascontiguousarray(np.loadtxt(src/(entry+'.csv'),delimiter=',',skiprows=1),dtype=np.float64)
        if a.ndim!=2 or len(a)<2 or a.shape[1]!=ncol or not (np.isfinite(a).all() and np.all(np.diff(a[:,0])>0)):
            raise ValueError('bad material table '+entry)
        a.setflags(write=False)
        tables.append(a)
    return tables


@lru_cache(maxsize=1)
def provider():
    """从本版源文件在隔离的临时目录编译。拒绝复用外部动态库。"""
    with tempfile.TemporaryDirectory(prefix='j599_s5_') as folder:
        out = Path(folder)/'rig.so'
        subprocess.run(['g++','-std=c++17','-fPIC','-shared','-O3','-ffp-contract=off',
                        str(src/'rig.cpp'),'-o',str(out)],check=True)
        module = ct.CDLL(str(out))
    V,I,A = ct.c_void_p,ct.c_int,ct.c_char_p
    f = module.run_rig
    f.argtypes = [V,I,V,I,I,I,V,V,V,V,V,V,I,I,ct.c_double,V,V,V,I,V,I,A,I,V,V,I]
    f.restype = I
    return f


def _advance(inputs,cfg,interval,substeps,q0,v0,until_clear,memory,native):
    plan = np.ascontiguousarray(inputs,dtype=np.float64)
    if plan.ndim!=2 or plan.shape[1] not in (6,7) or len(plan)<2 or not np.isfinite(plan).all():
        raise ValueError(fields_input)
    if plan.shape[1]==6:
        plan = np.c_[plan,np.zeros(len(plan))]
    if np.min(plan[:,[3,5,6]])<0:
        raise ValueError('negative drive stiffness or damping')
    if not isinstance(substeps,(int,np.integer)) or not 1<=substeps<=2**31-1:
        raise ValueError('positive integer substeps')
    if not np.isfinite(interval) or interval<=0:
        raise ValueError('bad time step')
    q0 = np.ascontiguousarray(initial(cfg) if q0 is None else q0,dtype=np.float64)
    v0 = np.ascontiguousarray(np.zeros(3) if v0 is None else v0,dtype=np.float64)
    if q0.shape!=(3,) or v0.shape!=(3,) or not np.isfinite(q0+v0).all():
        raise ValueError('bad initial state')
    pars = cfg.values()
    tables = _tables(cfg.variant,cfg.shield_table,cfg.pin_table)
    radial = tables[2][:,2]
    ramp = tables[2][:,3]
    if np.any(radial<0.) or (cfg.shield_cone and
                             np.any((radial>0.) & (abs(ramp)*cfg.mu_shield>=radial))):
        raise ValueError('EMI resultant outside the contact law')
    if cfg.mu_pin*np.max(tables[-1][:,4])>=1:
        raise ValueError('pin slope outside range of friction law')
    dims = np.array([x.shape for x in tables],dtype=np.int32)
    planes = np.ascontiguousarray(G.planes,dtype=np.float64)
    rows = len(plan)-1
    a = np.empty((rows,len(columns)),dtype=np.float64)
    if native:
        b = np.empty((rows*substeps,len(native_columns)),dtype=np.float64)
    done = ct.c_int(0)
    msg = ct.create_string_buffer(512)
    if memory.shape!=(N_MEMORY,) or memory.dtype!=np.float64 or not memory.flags.c_contiguous or not memory.flags.writeable:
        raise ValueError('invalid continuation memory')
    err = provider()(pars.ctypes.data,len(pars),planes.ctypes.data,len(planes),
                     round(G.fixed[0]/P),round(G.fixed[-1]/P),dims.ctypes.data,
                     *[v.ctypes.data for v in tables],plan.ctypes.data,rows,substeps,interval,
                     q0.ctypes.data,v0.ctypes.data,a.ctypes.data,len(columns),
                     b.ctypes.data if native else None,len(native_columns),
                     msg,int(until_clear),ct.byref(done),memory.ctypes.data,len(memory))
    if err:
        raise RuntimeError(msg.value.decode())
    def record(z,names):
        if not np.isfinite(z).all():
            raise RuntimeError('non-finite output')
        return z.view([(key,'f8') for key in names]).reshape(-1).view(np.recarray)
    trace = record(a[:done.value],columns)
    if native:
        return trace,record(b[:done.value*substeps],native_columns)
    return trace


def run(inputs,cfg=Setup(),interval=.001,substeps=64,q0=None,v0=None,until_clear=True,native=False):
    """相邻输入边界间线性插值。native=True 同时返回基本步末的高采样通道。"""
    return _advance(inputs,cfg,interval,substeps,q0,v0,until_clear,np.zeros(N_MEMORY),native)


class Rig:
    """跨阶段保留位置、速度、切向微滑和密封加载分支。"""
    def __init__(self,cfg=Setup(),q0=None,v0=None,interval=.001,substeps=64):
        self.cfg, self.interval, self.substeps = cfg, interval, substeps
        self.memory = np.zeros(N_MEMORY)
        self.t = 0.
        self.q = initial(cfg) if q0 is None else np.array(q0,float,copy=True)
        self.v = np.zeros(3) if v0 is None else np.array(v0,float,copy=True)

    def advance(self,inputs,native=False):
        """连续波形须重复相邻边界，阶跃则在下一段首行直接给定新值。"""
        result = _advance(inputs,self.cfg,self.interval,self.substeps,self.q,self.v,False,self.memory,native)
        r = result[0] if native else result
        r.t += self.t
        self.t += len(r)*self.interval
        self.q = np.array([r.D[-1],r.setback[-1],r.theta[-1]])
        self.v = np.array([r.v[-1],r.v_gap[-1],r.omega[-1]])
        return result

    def step(self,core_N=0.,sleeve_N=0.,torque_Nmm=0.,drive_k=0.,angle_rad=0.,drive_damping=0.,axial_damping=0.):
        u = [core_N,sleeve_N,torque_Nmm,drive_k,angle_rad,drive_damping,axial_damping]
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


def reference(rate=1.55, stiffness=3500., damping=30., travel=6.95, push=3., axial=.075, start_offset_deg=0.):
    """原 S4 同轴试验输入。采样 1 ms，后处理阈值不参与驱动。"""
    T = round(travel/rate,3)
    t,u = experiment(T,.001,stiffness,damping,travel,push,axial)
    start = T+.77
    u[:,4] = np.where(t<.19+T,start_angle()+np.clip(rate*(t-.19),0.,travel),u[:,4])
    u[t>=start,4] = start_angle()+2*np.pi-np.clip((t[t>=start]-start)*rate,0.,2*np.pi+.32)
    if start_offset_deg:
        u[:,4] += math.radians(start_offset_deg)
    return t,u
