"""Preserve the actuator-encoder history where an already-loaded
quiet hold changes to a small transfer test. No safety limit is changed."""
from 支点 import *
from 续到撤手 import once
def correction(src):
    origin='        gap=first?travel:lowpass(gap,travel,.045);'
    body='''        // The settled grip continues into the loaded probe. Keep the
        // 45 ms lag matched to bridge history across that boundary.
        const bool continued=(x.mode==5. && x.proof==1. && last_index>=0.);
        gap=first&&!continued?travel:lowpass(gap,travel,.045);'''
    return once(src,origin,body)
def policy(u,name):
    from 策略 import policy as initial
    from 运动测矩 import policy as moving
    if name in ('transit','coherent'):a=moving(u,'transit')
    else:
        assert name=='handoff'
        a=initial(u,'bounded')
    if name in ('handoff','coherent'):
        f='control/load_guard.hpp';source=(u/'G11/新策略/联试整程/A/模型'/f).read_text()
        a[f]=correction(source)
    return a
