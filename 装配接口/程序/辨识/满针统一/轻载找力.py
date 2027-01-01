"""Test pressure only when a loaded turn uses a complete flute width
without demonstrating a three-finger grip. Keep the wrist trajectory,
sensing, limiting, contact physics and scoring entirely unchanged.
"""
from 指令 import once
def guard(s):
    t='inline thread_local bool braced=false;'
    s=once(s,t,t+'\ninline thread_local double locating_load=0.;')
    return once(s,'                    if(turn)nominal=19.6;',
                  '                    if(turn)nominal=locating_load>0.?locating_load:19.6;')
def light(s):
    k='                load_report=reg.update(rcv);'
    return once(s,k,'''                // The supported nominal radial effort applies only
                // while it can be used. During unconfirmed acquisition,
                // choose the geometric mean of the smooth and unit-gain
                // contact estimates at service torque. This is an effort
                // command, never proof of interface motion.
                tripod::locating_load=0.;
                if(flat && support && mark.bearing && mark.advance>=14.605-7.85 &&
                   !touch.useful && !reg.active && !bridge.bad &&
                   twist_start-sensor.q[5]>=(1.98+.20)*rad-1.e-10){
                    const double shear=service()/(.003*tripod::radius);
                    tripod::locating_load=std::min(19.6,shear/std::sqrt(tripod::mu));
                }
'''+k)
