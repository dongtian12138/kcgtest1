"""Physical simulation inputs, checked independently of the supply distribution."""
from math import isfinite

DEFAULTS = dict(half_arc_deg=39., cable_turn_deg=45., seconds=405., finger_cap_nm=4., ring_grip_mu=.45)

def validate(overrides):
    if not isinstance(overrides, dict) or overrides.keys() - DEFAULTS.keys():
        raise ValueError('未知的工装或搜索选项')
    cfg = {**DEFAULTS, **overrides}
    for k, x in cfg.items():
        if type(x) not in (int,float) or not isfinite(x) or x <= 0.:
            raise ValueError('配置应为有限正数 '+k)
    # One symmetric sweep of [-180,+180] already covers every possible phase.
    # The line budget itself is a property of the proposed rig, not the search.
    if not .5 <= cfg['half_arc_deg'] <= 180.:
        raise ValueError('模拟双向单侧弧段应为 0.5 至 180 度')
    if not 2. <= cfg['seconds'] <= 3600.:
        raise ValueError('模拟搜索记录支持 2 至 3600 秒')
    cfg['seconds'] = round(cfg['seconds'] * 240) / 240
    return cfg
