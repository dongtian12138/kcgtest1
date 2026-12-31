"""Freeze a loaded wrist phase while the fingers settle on the detected
facets. Elapsed plant time, guard clocks and measured motion never stop."""
from 指令 import once
from 整段旋进 import acquire

def settle(s):
    s=acquire(s)
    k='        double capture=0.;'
    s=once(s,k,k+'''
        double contact_clock=-1.,seat_angle=0.;
        // Close the estimated missing joint displacement at the normal
        // 0.035 rad/s rate and allow one bridge-settling interval.
        const double search=service()/(.003*tripod::radius*std::sqrt(tripod::mu));
        const double delay=4.*.045+.16282*std::max(0.,19.6-search)/(.035*120.);''')
    k='                const double moving=std::max(0.,age-build_time);'
    s=once(s,k,'''                const double wall_motion=std::max(0.,age-build_time);
                if(survey && contact_clock<0. && touch.useful && !touch.lost &&
                   brake_start<0. && !reg.active && !bridge.bad){
                    contact_clock=wall_motion;
                    seat_angle=rotation;
                    N+=std::lround(delay/dt);
                }
                const double spent=contact_clock<0.?0.:wall_motion-contact_clock;
                const bool seated_pause=contact_clock>=0. && spent<delay;
                const bool listening=contact_clock>=0. && rotation-seat_angle<.2 && !attained();
                const double moving=wall_motion-std::min(spent,delay);''')
    s=once(s,'                if(delivered && support && flat && clamp.high.n>=24 &&',
            '                if(delivered && support && flat && !listening && clamp.high.n>=24 &&')
    k='                a.goal[5]=start[5]-rad*r[2]*ramp;'
    s=once(s,k,'''                if(seated_pause){
                    ramp=rotation/r[2];speed=0.;
                }
'''+k)
    return s
