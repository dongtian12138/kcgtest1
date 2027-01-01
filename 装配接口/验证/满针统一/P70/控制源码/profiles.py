"""Unit-aware experiment settings. Simulation input, never a hardware configuration."""
import math
import tomllib
from pathlib import Path

# Units are mm, s, N, N mm. Rotation is in degrees except tilt and motor speed.
# A zero warning or limit disables this simulated cut-out only.
# The port description contains only field names and decimal defaults.
# The simulation and the independent C++ replay consume this same order.
def _fields():
    from re import fullmatch
    schema=Path(__file__).parent/'control'/'fields.hpp'
    tables={'SETTING':{},'SOURCE':{}}
    for line in schema.read_text(encoding='ascii').splitlines():
        line=line.strip()
        if not line or line.startswith('//'):
            continue
        item=fullmatch(r'(SETTING|SOURCE)\(([a-z][a-z_0-9]*), ([0-9e.+-]+)\)',line)
        if not item:
            raise ValueError(f'Invalid control field: {line!r}')
        group,name,value=item.groups()
        if any(name in t for t in tables.values()) or (group=='SETTING' and tables['SOURCE']):
            raise ValueError(f'Duplicate or misplaced control field: {name}')
        tables[group][name]=float(value)
    return tables['SETTING'],tables['SOURCE']


CONTROL,PLANT=_fields()
LEGACY = {**CONTROL, **PLANT, "rate":.4}
# 'bench' is a starting hypothesis. Every extra limit here is an experiment choice.
BENCH = dict(LEGACY,seek_n=.20, try_n=.12, insert_n=.22, fraction=.5,average_ticks=24,
             rate=1., brake_deg=8., approach=.38, feed=.27, xy_rate=.24, tilt_rate=.004,
             motor_rate=.30,cart_xy=0.,cart_z=0.,cart_tilt=0.,cart_yaw=0.,
             threshold_axial=0.,threshold_side=0.,threshold_bending=0.,threshold_twist=0.,
             drift_moment=0.,drift_twist=0.,reverse_moment=0.,jam_side=0.,jam_twist=0.,
             rub_threshold=0.,rub_moment=0.,ramp_side=0.,ramp_moment=0.,roll_guard=0.,
             source_force=.05,source_moment=.5,align=0.,run_force=.060,release_n=.09,
             verify_n=.12,application=1.)
# Maintain the scan through a momentary loss of support. A measurable stroke then permits braking.
GLIDE = dict(BENCH,guide_n=.20,seek_n=.25,latch_bins=2.,slow_ratio=.1,
             brake_deg=12.,rate=1.2,extra_mm=.2,bypass_deg=1.)
LISTEN=dict(GLIDE,baseline_factor=3.,learn=1.,adaptive_floor=1.,run_force=0.,
            retry_guide_n=.32,preload_z=0.,preload_xy=0.,tare_max_z=0.,tare_max_xy=0.)
PROFILES={"listen":LISTEN,"glide":GLIDE,"legacy":LEGACY,"bench":BENCH,"ideal":dict(BENCH,align=1.,application=0.,source_force=0.,source_moment=0.)}

def validate(p):
    if not isinstance(p,dict) or set(p)!=set(LEGACY):
        raise ValueError("试验参数名缺失或错误")
    for k,v in p.items():
        if type(v) not in (int,float) or not math.isfinite(v) or v<0:
            raise ValueError(k)
    for k in "seek_n guide_n try_n insert_n rate brake_deg approach feed xy_rate tilt_rate probe_rate probe_n retreat damping progress_s cycle_s sense_time".split():
        if p[k]<=0:raise ValueError(k)
    if not 1<=p['average_ticks']<=240 or int(p['average_ticks'])!=p['average_ticks']:raise ValueError('average_ticks')
    if not 0<=p['fraction']<1:raise ValueError('fraction')
    if p['defer_first'] not in (0,1):raise ValueError('受阻换向应为 0 或 1')
    if p['application'] not in (0,1,2) or p['learn'] not in (0,1):raise ValueError("观测方式")
    if p['input_hz'] not in (1920,960,480,240,120,100):raise ValueError("原始采样频率")
    if p['slow_ratio']>1 or int(p['latch_bins'])!=p['latch_bins']:raise ValueError('制动设置')
    return {k:float(p[k]) for k in LEGACY}

def select(name, path=None, **change):
    p=PROFILES[name].copy()
    if path:p.update(tomllib.loads(Path(path).read_text(encoding='utf8')))
    p.update({k:v for k,v in change.items() if v is not None})
    return validate(p)
