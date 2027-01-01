"""Use one bounded positive sector for an already supported stroke.
Optical and motor limits, loss detection, recoil, verification sector
and protective opening remain independent and unchanged.
"""
from 指令 import once

def through(s):
    # The prior nonzero release-test torque (service) was also used as
    # an implicit *minimum* to continue through the low-torque portion
    # of a turn. Forceful tasks need a load path through that portion.
    # Require a resolved resisting moment over the same filtered window
    # and the mechanical gripping conditions. This grants motion only.
    k='''                   clamp.high.n>=24 && clamp.high.torque>service() &&
                   tripod::min3(bridge.smooth)>bridge.band()){'''
    return once(s,k,'''                   clamp.high.n>=24 &&
                   (clamp.high.torque>service() ||
                    (clamp.high.torque>3.*reference.sm && clamp.high.axial>3.*reference.sf &&
                     reference.opened && mark.bearing)) &&
                   tripod::min3(bridge.smooth)>bridge.band()){''')

def stroke(s,method):
    from 卸手回退 import unloading
    from 换握保持 import committed
    from 传矩保持 import bounded
    if method=='continuous_drive':
        s=committed(s)
    elif method=='continuous_scan':
        s=bounded(s)
    else:raise KeyError(method)
    if 'const bool free_drive='not in s:s=unloading(s,'neutral')
    return through(s)
