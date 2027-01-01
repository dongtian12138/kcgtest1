"""零常预紧的后止推等效轮廓。长度 mm，theta 从电缆端看顺时针为正。
lift() 已包含装配相位。主模型为双面配坡的合成轮廓，入口圆滑化仅作对照。
"""
import math
import numpy as np
from .spec import config

ref = config['ratchet']
phase0 = math.radians(ref['phase_deg'])
crest_half = ref.get('crest_half_deg',0.)
crown = ref.get('crown_blend_deg',0.)


def local(psi, n=ref['count'], phase=phase0):
    """到最近坡顶的有符号角，rad。"""
    p = math.tau / n
    return np.remainder(np.asarray(psi) + phase + p / 2, p) - p / 2


def lift(psi, n=ref['count'], height=ref['height'], half_width_deg=ref['half_width_deg'],
         phase=phase0, rounding_deg=0., crest_half_deg=crest_half, crown_blend_deg=crown):
    """几何接触时，后止推相对平区提前承载的距离。平区外的斜面延长线不改变刚体净空。"""
    u = np.maximum(0.,abs(local(psi, n, phase))-math.radians(crest_half_deg))
    w, e, b = map(math.radians, (half_width_deg-crest_half_deg, rounding_deg, crown_blend_deg))
    if e<0 or b<0 or b+e>=w or w+e+math.radians(crest_half_deg) >= math.pi/n or height < 0 or crest_half_deg < 0:
        raise ValueError('凸包宽度或高度无效')
    # b is the full blend length of the effective crest. e separately
    # rounds the buried transition at the foot for sensitivity tests.
    a = np.where(u < b, .5 * (u*u/b+b), u) if b>0 else u
    d = w - a
    v = np.where(d < e,np.maximum(0.,d+e)**2/(4*e),d) if e>0 else np.maximum(0.,d)
    return height/(w-.5*b) * v


def free_travel(psi, play=config['shell']['ring_free_travel'], **geometry):
    return play - lift(psi, **geometry)


def slope_arm(mu, radius=ref['radius'], height=ref['height'],
              half_width_deg=ref['half_width_deg'], crest_half_deg=crest_half, crown_blend_deg=crown):
    """匀速、单斜面滑动，给出 |M| / |F_axial| [mm]，只用于独立验算。"""
    a = height / (math.radians(half_width_deg-crest_half_deg-.5*crown_blend_deg) * radius)
    if mu * a >= 1:
        raise ValueError('无该假设下的稳定滑动解')
    return radius * (a + mu) / (1 - mu*a)
