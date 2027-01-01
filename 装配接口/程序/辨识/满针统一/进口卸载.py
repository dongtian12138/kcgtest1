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

def seek(s):
    """Continue this grasp after a light, compliant realignment.
    No extension of the wrist sector. A second resistance ends the stroke."""
    s=clear(s)
    s=once(s,'        double inhibited=-1.,blocked_goal=0.,return_arc=0.,return_time=0.;',
       '''        double inhibited=-1.,blocked_goal=0.,return_arc=0.,return_time=0.;
        double resume=0.,repeat_time=0.;''')
    s=once(s,'''                        N=hanging?std::min(N,stop_at):stop_at;''',
        '''                        N=hanging?std::min(N,stop_at):stop_at;
                        if(return_arc>0.){
                            resume=inhibited+return_time+transfer_j::move_s;
                            repeat_time=1.875*(r[2]-blocked_goal+return_arc)/11.;
                            N=int(std::lround((resume+repeat_time)/dt));
                            edge_packets=0;
                        }''')
    s=once(s,'''                    if(!reg.active && !bridge.bad && return_time>0.){
                        ramp=(blocked_goal-return_arc*smooth((age-inhibited)/return_time))/r[2];
                    }else ramp=rotation/r[2];
                    speed=0.;drive_fraction=0.;''',
        '''                    speed=0.;drive_fraction=0.;
                    if(!reg.active && !bridge.bad && return_time>0.){
                        ramp=(blocked_goal-return_arc*smooth((age-inhibited)/return_time))/r[2];
                        if(age>=resume && repeat_time>0.){
                            const double x=std::clamp((age-resume)/repeat_time,0.,1.);
                            const double left=r[2]-blocked_goal+return_arc;
                            ramp+=left*smooth(x)/r[2];
                            speed=left*30.*x*x*(1.-x)*(1.-x)/repeat_time;
                            if(delivered){
                                const double load=sensor.measured[5]-a.bias[5]-1000.*reference.ref_m;
                                const double support_m=tripod::radius*std::max(r[3],f[2]-reference.ref_f);
                                edge_packets=load>support_m+3000.*std::sqrt(2.)*reference.sm?edge_packets+1:0;
                                if(edge_packets>=6){
                                    return_time=0.;
                                    N=std::min(N,i+1+int(std::lround(4.*.045/dt)));
                                }
                            }
                        }
                    }else ramp=rotation/r[2];''')
    s=once(s,'''                if(inhibited>=0.){
                    // Bleed axial loading''','''                if(inhibited>=0. && return_time>0. && age>=inhibited+return_time){
                    const double settle=smooth((age-inhibited-return_time)/1.5);
                    const double push=settle*r[3]+reference.ref_f-f[2];
                    v=std::clamp((7.62/360.)*speed+.26*push+.65*(a.goal[2]-sensor.q[2]),-r[5],r[5]);
                }else if(inhibited>=0.){
                    // Bleed axial loading''')
    return s

def nose(s):
    # The wrist wrench is transported to the arm's tool datum.
    # Use the last low-load touch to locate the ring nose, not the
    # grip centre, as the compliant pivot during unjamming.
    x=seek(s)
    return once(x,'''                if(release_edge&&!following&&!bridge.bad){
                    const double h=42.6;''',
      '''                if(release_edge&&!following&&!bridge.bad){
                    const double h=(!hanging && mark.samples>=60. && !mark.reject)?
                                    mark.chosen:42.6;''')

def line(s):
    """Estimate a direction from the *loaded* reaction at the guide.
    Once the ring is backed off there may be too little force to measure
    direction. Sweep one guide clearance during the existing light dwell."""
    s=seek(s)
    s=once(s,'        double resume=0.,repeat_time=0.;','''        double resume=0.,repeat_time=0.;
        tripod::V tip_correction{};
        const double guide_plane=mark.chosen+7.85;''')
    s=once(s,'                            resume=inhibited+return_time+transfer_j::move_s;', '''                            const double h=guide_plane;
                            tripod::V moment={f[3]+h*f[1],f[4]-h*f[0],0.};
                            const double clearance=2.*(17.9705-17.837147)/7.85;
                            const double threshold=3.*std::hypot(1000.*reference.sm,h*reference.sf);
                            tip_correction=tripod::scale(clearance/std::max(threshold,tripod::norm(moment)),moment);
                            resume=inhibited+return_time+transfer_j::move_s;''')
    k='''                if(release_edge&&!following&&!bridge.bad){
                    const double h=42.6;'''
    s=once(s,k,'''                if(!hanging && inhibited>=0. && !bridge.bad){
                    const double x=age-inhibited-return_time;
                    const double ds=return_time>0.?smooth(x/transfer_j::move_s)-smooth((x-dt)/transfer_j::move_s):0.;
                    for(int k=0;k<2;k++){
                        const double pivot=(k?1.:-1.)*guide_plane*tip_correction[1-k]*ds;
                        a.goal[k]=std::clamp(a.goal[k]+pivot,origin[k]-1.5*dt,origin[k]+1.5*dt);
                        a.goal[k+3]+=ds*tip_correction[k];
                    }
                }else if(hanging&&!following&&!bridge.bad){
                    const double h=42.6;''')
    return s

def consistent(s):
    """The same overhung bending and torsion test guards both spins.
    Torque alone can come from a normally aligned working flank."""
    s=line(s)
    k='            if(capturing && (hanging || !lead_observed) && !reg.active && !bridge.bad){'
    s=once(s,k,'''            auto off_axis=[&](){
                const double R=tripod::radius;
                const double F=std::max(0.,f[2]-reference.ref_f);
                const double noise=3000.*std::hypot(reference.sm,reference.sm);
                const double M=sensor.measured[5]-a.bias[5]-1000.*reference.ref_m;
                return std::hypot(f[3],f[4])>R*std::max(0.,f[2])+noise &&
                       F>3.*reference.sf && M>R*std::max(r[3],F)+noise;
            };
'''+k)
    s=once(s,'''                        outside>0. && F>3.*reference.sf &&
                        M-1000.*reference.ref_m>R*std::max(r[3],F)+noise;''',
        '                        off_axis();')
    return once(s,'''                                const double load=sensor.measured[5]-a.bias[5]-1000.*reference.ref_m;
                                const double support_m=tripod::radius*std::max(r[3],f[2]-reference.ref_f);
                                edge_packets=load>support_m+3000.*std::sqrt(2.)*reference.sm?edge_packets+1:0;''',
        '                                edge_packets=off_axis()?edge_packets+1:0;')

def span(s):
    # The wrench alone cannot locate the axial plane where transverse
    # load passes from the grip to the guide. The midpoint minimizes
    # maximum moment error for a plane in this interval. The geometric
    # pivot is still the socket entrance. No fitted station coefficient.
    x=consistent(s)
    return once(x,'                            const double h=guide_plane;',
      '''                            // Estimate eccentricity over the loaded span.
                            const double h=.5*(guide_plane+42.6);''')

def loaded(s):
    """Use the available angular clearance only until the loaded rim
    can carry the original light thrust. The servo's existing four-filter
    interval brings the tilt speed to zero before the next rotation."""
    x=span(s)
    x=once(x,'        tripod::V tip_correction{};',
        '        tripod::V tip_correction{};\n        double bearing_time=-1.;')
    return once(x,'''                    const double ds=return_time>0.?smooth(x/transfer_j::move_s)-smooth((x-dt)/transfer_j::move_s):0.;''',
    '''                    if(delivered && bearing_time<0. && x>=1.5 &&
                       f[2]-reference.ref_f>=r[3])bearing_time=x;
                    const double carry=bearing_time<0.?1.:1.-smooth((x-bearing_time)/(4.*.045));
                    const double ds=return_time>0.?carry*(smooth(x/transfer_j::move_s)-
                                                     smooth((x-dt)/transfer_j::move_s)):0.;''')

def rise(s):
    """Require a growing torsional event before changing the insertion
    axis. Merely holding above the tangential threshold is insufficient.
    The ordinary protective brakes and the stop on a second bind remain."""
    s=loaded(s)
    x=once(s,'        int edge_packets=0;','''        int edge_packets=0;
        double onset_torque=0.;''')
    return once(x,'''                    edge_packets=blocked?edge_packets+1:0;
                    if(edge_packets>=6){''','''                    if(blocked && !edge_packets)onset_torque=M;
                    edge_packets=blocked?edge_packets+1:0;
                    if(edge_packets>=6 && (hanging || M-onset_torque>noise)){''')

def remember(s):
    """Keep the measured correction through a lost supporting grip.
    Do not reset the command to its original tilt until there is at
    least one encoder bin of forward motion at the rim."""
    k='if(open_test && !reg.active && !bridge.bad && free_reference && mark.count>=2. && !mark.bearing && mark.advance<2.*article::half){'
    return once(s,k,'''if(open_test && !reg.active && !bridge.bad && free_reference && mark.count>=2. &&
                   !mark.bearing && mark.advance>trial.quant && mark.advance<2.*article::half){''')

def light_probe(s):
    """A programmed count of prior attempts is not proof of guidance.
    Draw the probe force from the existing low-load re-grasp action."""
    s=once(s,'        double bearing_time=-1.;','''        double bearing_time=-1.;
        const double align_force=capturing && !lead_observed ?
            std::min(r[3],r[19]):r[3];''')
    for before,after in [('M>R*std::max(r[3],F)+noise','M>R*std::max(align_force,F)+noise'),
        ('const double push=settle*r[3]+reference.ref_f-f[2];','const double push=settle*align_force+reference.ref_f-f[2];'),
        ('f[2]-reference.ref_f>=r[3])bearing_time=x;', 'f[2]-reference.ref_f>=align_force)bearing_time=x;')]:
        s=once(s,before,after)
    return s

def carry(s):
    # 'engaged' means a turn has been attempted, not that the initial
    # thread has taken up. Keep the existing first-grasp angular envelope
    # while earlier low-force touch cannot confirm positive insertion.
    old='''        if(mode==6 && !engaged && r[2]>0. && channel.valid && steering[0]==1.){'''
    return once(s,old,'''        const bool no_purchase=!mark.bearing && mark.count>=2. && !mark.reject &&
                mark.advance<=trial.quant && !reverse_done && !reg.active && !bridge.bad &&
                reference.opened && std::abs(reference.ref_f)<3.*reference.sf;
        if(mode==6 && (!engaged || no_purchase) && r[2]>0. && channel.valid && steering[0]==1.){''')
