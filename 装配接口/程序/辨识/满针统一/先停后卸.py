"""A forward command may stop on the first high wrist observation.
Do not pay out a stored twist before the independent approach window
has finished measuring it. Pressure relief and every trip take priority.
No change to the vote, challenge, waveform, sensors, or tested mechanics.
"""
from 指令 import once
def hold(s):
    k='''                    if(excess>0. && touch.useful && !touch.lost && !reg.active && !bridge.bad){
                        const double width=3.*std::hypot(reference.sm,reference.sm);'''
    s=once(s,k,'''                    if(excess>0. && attained() && touch.useful && !touch.lost && !reg.active && !bridge.bad){
                        const double width=3.*std::hypot(reference.sm,reference.sm);''')
    return s

def soft_return(s):
    # Immediately stop increasing roll as before. A transient overshoot
    # can still prompt unloading; only subtract the deficit already
    # present in the slow sensor at the time of the new wrist reading.
    k='                        const double yield=transport*std::clamp((excess-width)/(4.*width),0.,1.);'
    return once(s,k,'''                        const double deficit=std::max(0.,required_moment()-(packet.moment-reference.ref_m));
                        const double yield=transport*std::clamp((excess-width-deficit)/(4.*width),0.,1.);''')

def filtered(s):
    # Require the average of the current fast and the independent slow
    # approach window to carry an overshoot before actively unwinding.
    # No new averaging buffer or timing constant is introduced.
    k='                        const double yield=transport*std::clamp((excess-width)/(4.*width),0.,1.);'
    return once(s,k,'''                        const double deficit=std::max(0.,required_moment()-approach_window.crest);
                        const double yield=transport*std::clamp((excess-width-deficit)/(4.*width),0.,1.);''')
def matched(s):
    # The test rolls at the prescribed quintic speed. Use that same speed
    # envelope once, without squaring it again. Endpoints, maximum effort,
    # position, timings, force limits, and withdrawal checks do not change.
    return once(s,'tripod::probe_pressure=held_pressure+share*share*(smooth-held_pressure);',
           'tripod::probe_pressure=held_pressure+share*(smooth-held_pressure);')
