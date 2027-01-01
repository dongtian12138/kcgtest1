"""Test use of the existing lateral admittance and bounded pivot
when an initial probe detects large torque and bending together.
The original enter/exit, sensor and final evidence are unchanged."""
from 指令 import once
from 早期阻转 import early

def give(s):
    s=early(s)
    s=once(s,'                        N=std::min(N,i+1+int(std::lround(4.*.045/dt)));',
        '''                        // The normal short braking interval may
                        // end before the compliant pivot can traverse
                        // the available guide clearance.
                        const double settle=hanging?0.:2.*(17.9705-17.837147)/7.85/(4.*rad);
                        N=std::min(N,i+1+int(std::lround((4.*.045+settle)/dt)));''')
    s=once(s,'                const double origin[]={a.goal[0],a.goal[1]};',
        '''                const bool release_edge=hanging || inhibited>=0.;
                const double origin[]={a.goal[0],a.goal[1]};''')
    s=once(s,'hanging?relax:centre','release_edge?relax:centre')
    return once(s,'if(hanging&&!following&&!bridge.bad){','if(release_edge&&!following&&!bridge.bad){')

def coast(s):
    s=give(s)
    key="""                if(inhibited>=0.){
                    ramp=rotation/r[2];
                    speed=0.;drive_fraction=0.;
                }"""
    return once(s,key,"""                if(inhibited>=0.){
                    // Let the grip give under the wrist reaction.
                    // Use the same 0.26 mm/(N s) admittance at the measured
                    // grip radius as in lateral motion. It can return only
                    // the commanded angle of this same stroke.
                    const double load=f[5]-1000.*(reference.ref_m+3.*reference.sm);
                    const double recoil=.26*std::max(0.,load)/
                                    (tripod::radius*tripod::radius*rad);
                    const double give=hanging?0.:std::min(11.,recoil);
                    ramp=std::max(0.,rotation-dt*give)/r[2];
                    speed=0.;drive_fraction=0.;
                }""")

def clear(s):
    # Return inside the arc already paid for. The program's original
    # diagnostic excursion sets a probe length, not measured lost motion.
    s=give(s)
    s=once(s,'        double inhibited=-1.;',
        '        double inhibited=-1.,blocked_goal=0.,return_arc=0.,return_time=0.;')
    a=s.index('                        // The normal short braking interval')
    b=s.index('                    }',a)
    s=s[:a]+'''                        blocked_goal=rotation;
                        if(!hanging){
                            return_arc=std::min(std::max(0.,rotation),r[10]);
                            return_time=1.875*return_arc/11.;
                        }
                        const int stop_at=i+1+int(std::lround((4.*.045+return_time)/dt));
                        N=hanging?std::min(N,stop_at):stop_at;
'''+s[b:]
    return once(s,'''                    ramp=rotation/r[2];
                    speed=0.;drive_fraction=0.;''','''                    // Bounded back-off on an unsupported, resisting
                    // entrance. Reduce the original forward command only.
                    if(!reg.active && !bridge.bad && return_time>0.){
                        ramp=(blocked_goal-return_arc*smooth((age-inhibited)/return_time))/r[2];
                    }else ramp=rotation/r[2];
                    speed=0.;drive_fraction=0.;''')
