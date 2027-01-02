"""Control-only changes to the regulator. Never change the sensor, limit,
trip, shaft current, holding test, material, or contact solver."""
from 指令 import once

def change_pinch(mode,src):
    if mode=='survey_transfer':
        # The release latch, loss counter, sensing and limits stay intact.
        # Use the same machined flank and holding load for both entry and
        # exit from the temporary service-pressure floor.
        src=once(src,'struct Supervisor {','''inline double working_flank(){
    static const double h=.5*1.84*3.141592653589793/180.;
    static const double beta=std::atan2(.355-24.*(1.-std::cos(h)),24.*std::sin(h));
    return beta;
}
inline constexpr double holding_radial=.55/(.003*mu*radius);
struct Supervisor {''')
        src=once(src,'''                        static const double h=.5*1.84*3.141592653589793/180.;
                        static const double beta=std::atan2(.355-24.*(1.-std::cos(h)),24.*std::sin(h));''',
                     '''                        const double beta=working_flank();''')
        src=once(src,'''                        static const double a=.5*1.84*3.141592653589793/180.;
                        static const double flank=std::atan2(.355-24.*(1.-std::cos(a)),24.*std::sin(a));''',
                     '''                        const double flank=working_flank();''')
        return once(src,'                        nominal=recontact?std::clamp(X,entry,19.6):19.6;',
            '''                        // After an overload, use the existing smooth-ring
                        // holding load until measured support returns.
                        nominal=reset>0.?std::clamp(X,holding_radial,19.6):
                                recontact?std::clamp(X,entry,19.6):19.6;''')
    if mode=='one_rearm':
        return once(change_pinch('fresh_support',src),
             'nominal=retrying?std::clamp(X,service,19.6):',
             'nominal=reset>0.?std::clamp(X,service,19.6):')
    if mode=='fresh_support':
        return once(src,'                        nominal=recontact?std::clamp(X,entry,19.6):19.6;',
            '''                        // A protective release invalidates the previous
                        // purchase estimate. On the newly surveyed band,
                        // start from the existing light proof load on a
                        // smooth ring and recover with observed torque.
                        const double service=.55/(.003*mu*radius);
                        nominal=retrying?std::clamp(X,service,19.6):
                                recontact?std::clamp(X,entry,19.6):19.6;''')
    if mode=='direct_flank':
        # Test the torque-controlled pressure during every loaded drive.
        # The separate evidence for renewing a lost grip is unchanged.
        return once(src,'nominal=recontact?std::clamp(X,entry,19.6):19.6;',
               'nominal=std::clamp(X,entry,19.6);')
    if mode=='cone_preview':
        from 随载握压 import light
        return light(src)
    if mode=='free_grip':
        from 随载握压 import free_grip
        return free_grip(src)
    if mode.startswith('probe_fall_'):
        return change_pinch(mode.removeprefix('probe_fall_'),src)
    if mode in ('confirmed_seal','settled_share','rim_reserve','paired_view','paired_window','guided_unload','clear_lift','sector_load','ready_load','rebound_lift','proof_no_feed','shallower_land','rim_vote','rim_envelope','rim_exchange','rim_between','rim_median','rim_radius','pivot_rim'):
        from 共同带载 import confirmed
        return confirmed(src)
    if mode in ('flank_normal','flank_spring','coherent_return','coherent_rate'):
        from 共同带载 import projected
        return projected(src,mode=='flank_spring')
    if mode in ('flank_entry','live_support'):
        k='                    if(turn)nominal=19.6;'
        return once(src,k,"""                    if(turn){
                        // During the first approach, reserve radial space
                        // for one loaded flank even before the other pads
                        // have begun to contribute. Project the pre-existing
                        // 27.6 N budget along that limiting direction.
                        static const double h=.5*1.84*3.141592653589793/180.;
                        static const double beta=std::atan2(.355-24.*(1.-std::cos(h)),24.*std::sin(h));
                        static const double entry=27.6*std::cos(beta+std::atan(mu));
                        nominal=braced?19.6:std::min(19.6,entry);
                    }""")
    if mode=='effort_entry':
        # Take up the load with just the existing service pressure.
        # Restore the common spring law once the three fingers support
        # the turn. T and F come only from the current wrist packet.
        k='                    if(turn)nominal=19.6;'
        return once(src,k,"""                    // While acquiring purchase, the required radial
                    // effort is the wrist demand on a smooth cylinder.
                    // Never add radial effort above the original spring.
                    if(turn)nominal=braced?19.6:std::min(19.6,normal_plan);""")
    if mode in ('shear_rate','shared_hold'):
        from 剪力带宽 import match
        return match(src)
    if mode=='locating_load':
        from 轻载找力 import guard
        return guard(src)
    if mode in ('yield_roll','anticipate_roll','rate_roll','continuous_return','power_hold','torque_change'):
        if 'const double duty=1.12*avg(e.side)/ratio;'in src:return src
        from 三指分担 import supported
        return supported(src)
    if mode=='tripod_budget':
        from 三指分担 import tripod_budget
        return tripod_budget(src)
    if mode in ('supported','shared_duty','cutover','relax','discharge','recapture','proof_fixed','excited','pulse_speed','work_budget'):
        from 三指分担 import supported
        return supported(src)
    if mode=='cone':
        from 三指分担 import cone_header
        return cone_header(src)
    if mode=='elastic':
        from 三指分担 import elastic
        return elastic(src)
    if mode=='cushion':
        from 三指分担 import cushion
        return cushion(src)
    if mode in ('acquire','settle'):
        from 整段旋进 import acquire_guard
        return acquire_guard(src)
    if mode=='tactile':
        from 整段旋进 import tactile_header
        return tactile_header(src)
    if mode in ('light','weakest','responsive','efficiency'):return light_header(change_pinch('retain',src))
    if mode not in ('passive','spring_hold','preload','continue_grip','qualify','measured','brake','discrete','damped','retain','soft_stop'):return src
    k='inline thread_local bool flat_finish=false;'
    src=once(src,k,k+'\ninline thread_local bool braced=false;')
    k='''                    if(x.proof&&x.age>2.5)v=std::min(0.,v);'''
    if mode=='passive':
        replace='''                    // Let the existing joint stiffness carry the contact.
                    // A pressure chase under load may unload another pad.
                    if(turn && braced)v=0.;'''
    elif mode=='spring_hold':
        replace='''                    // Slow pressure balancing once purchase is established.
                    // Relief, saturation and the independent guard follow.
                    if(turn && braced)
                        v=bound((normal_goal-sense)*.163/(4.*tau*stiff[k]),approach);'''
    else:
        replace='''                    // A common elastic preload held on three supporting pads.
                    // Relax the stored closure toward the low-speed load
                    // distribution. Do not chase each inferred side force.
                    if(turn && braced){
                        const double z=e.axial_sum/3.;
                        const double gap=(.16282*19.6-.07803*z)/stiff[k];
                        v=bound((gap-(x.old[k]-x.q[k]))/(4.*tau),approach);
                    }'''
    return once(src,k,replace+'\n'+k)
def command(mode,s):
    k='                load_report=reg.update(rcv);'
    s=once(s,k,'''                tripod::braced=mode==6 && flat && touch.useful && !touch.lost &&
                                !reg.active && !bridge.bad;
'''+k)
    return s

def complete_drive(s):
    """Treat crossing the benchmark as evidence to request a bounded
    verification travel. Do not infer a shoulder or alter the pass gate."""
    s=once(s,'        double carry_until=0.;','''        double carry_until=0.;
        double measured_start=-1.;''')
    s=once(s,'                bool reserve=envelope>=r[2]-last_unload[10];','''                bool reserve=envelope>=r[2]-last_unload[10];
                // The wrist can attain the direct-drive benchmark
                // during compression. Preserve useful contact through
                // at most one additional proof arc. A loss of load or
                // either of the original limits can stop it earlier.
                if(flat && support && attained() && measured_start<0.)
                    measured_start=rotation;
                const bool finish=measured_start>=0. &&
                    (rotation-measured_start+transport*(.5*brake_time+2.*dt)>=transfer_j::stroke ||
                       clamp.high.torque<service());''')
    s=once(s,'!carrying && !touch.lost && !attained()', '!carrying && !touch.lost && !finish')
    s=once(s,'if(carrying)reserve=attained()', 'if(carrying)reserve=finish')
    s=once(s,'if(support && flat && (touch.lost||attained()))reserve=true;',
          'if(support && flat && (touch.lost||finish))reserve=true;')
    return s

def qualifying(s):
    # A seated contact still has to pass the original 600 packet challenge
    # and the load transfer checks. Allow a natural pressure recovery while
    # the wrist is stopped, never credit elapsed time or an estimated force.
    k='        bool building=support;'
    s=once(s,k,k+'''
        const bool consolidate=mode==0 && flat && release.armed &&
            j==release.station+1 && attained() && !reg.active && !bridge.bad;''')
    k='                reserve_guard.add(bridge.smooth);\n            if(mode==6&&delivered'
    s=once(s,k,'''                reserve_guard.add(bridge.smooth);
            if(consolidate && delivered && age>=r[1]-.005 &&
                 age<r[1]+transfer_j::move_s && !reg.active && !bridge.bad &&
                 !reserve_guard.eligible(bridge.band())){
                // Allow only one short interval each time. A safety event
                // or the normal capacity test terminates the extra dwell.
                N=std::max(N,i+1+p.sys.hz/100);
            }
            if(mode==6&&delivered''')
    k='''                    const double v=std::clamp((f[2]-demand)*r[3],-r[4],r[4]);
                    a.goal[2]=std::clamp(a.goal[2]+dt*v,start[2],start[2]+r[5]);'''
    s=once(s,k,'''                    if(flat && attained()){
                        // Maintain rather than bleed the already measured
                        // low thrust while rolling. No extra press at release.
                        const double v=std::clamp((f[2]-demand)*.26+
                            (sensor.q[2]-a.goal[2]),-2.,2.);
                        a.goal[2]=std::clamp(a.goal[2]+dt*v,start[2]-1.,start[2]+r[5]);
                    }else{
                        const double v=std::clamp((f[2]-demand)*r[3],-r[4],r[4]);
                        a.goal[2]=std::clamp(a.goal[2]+dt*v,start[2],start[2]+r[5]);
                    }''')
    return s

def torque_brake(s):
    """At purchase stop the loaded rotation by measured torque, while
    leaving a full proof and transfer mandatory. The reference comes from
    the independent S4-C 1.50 Nm drive-limit run. Neither reference
    condition can authorize opening."""
    k='        const double brake_time=std::min(4.*.045,mode==6?r[8]:0.);'
    s=once(s,k,'''        double brake_time=std::min(4.*.045,mode==6?r[8]:0.);
        double short_load[6]{},recent_sum=0.;
        int recent_packets=0;''')
    k='                const bool finish=measured_start>=0. &&'
    return once(s,k,'''                if(delivered && support && flat){
                    const double packet_moment=(sensor.measured[5]-a.bias[5])*.001-reference.ref_m;
                    auto& previous=short_load[recent_packets++%6];
                    recent_sum+=packet_moment-previous;
                    previous=packet_moment;
                }
                const bool at_limit=measured_start>=0. && recent_packets>=6 &&
                        recent_sum/6.>1.50+3.*std::hypot(reference.sm,reference.sm);
                if(at_limit && brake_start<0.)brake_time=.045;
                const bool finish=at_limit || (measured_start>=0. &&''').replace(
                    '                       clamp.high.torque<service());','                       clamp.high.torque<service()));')

def discrete(s):
    # Stop at the next delivered command on a measured torque ceiling.
    # No reset of angular velocity, command reversal or efficiency change.
    return once(s,'if(at_limit && brake_start<0.)brake_time=.045;',
                   'if(at_limit && brake_start<0.)brake_time=tripod::dt;')

def bleed(s):
    # Retire a common fraction of stored closure during the first torque
    # decay. The transition is driven by the wrist sensor, never stop load.
    k='                guards.write((const char*)&rcv,sizeof(rcv));'
    return once(s,k,'''                if(consolidate && !reg.active && !bridge.bad){
                    const double observed=.001*f[5]-reference.ref_m;
                    if(observed>fixture_reference){
                        // Reduce a greater load first. Leave the existing
                        // faster releases and all alarms in charge.
                        const double v=std::min(.070,
                            std::max(0.,observed-fixture_reference)/(3.*.0236)*.163/(.095*120.));
                        for(int k=0;k<3;++k)
                            load_report.act[k]=std::min(load_report.act[k],std::max(rcv.q[k],previous_command[k]-tripod::dt*v));
                    }
                }
'''+k)

def final_rate(s):
    """Return to the low-speed service-power scale after crossing the
    approach torque. Avoid arriving at the end stop with excess speed."""
    s=once(s,'        double measured_start=-1.;','''        double measured_start=-1.,first_limit_s=-1.;''')
    s=once(s,'                    measured_start=rotation;', '''                    {measured_start=rotation;first_limit_s=moving;}''')
    return once(s,'                    speed=transport*drive_fraction;','''                    speed=transport*drive_fraction;
                    if(first_limit_s>=0.){
                        const double final=last_unload[7]*.001/1.50;
                        const double transition=smooth((moving-first_limit_s)/(4.*.045));
                        speed*=1.+transition*(final-1.);
                    }''')

def light_header(raw):
    # A separate task-space normal reference for a confirmed high
    # torque in this grip. No force limit, observer or alarm changes.
    s=once(raw,'inline thread_local bool braced=false;','''inline thread_local bool braced=false;
inline thread_local double probe_pressure=0.;''')
    k='                if(x.proof&&x.age>2.5){'
    s=once(s,k,'''                if(x.proof && probe_pressure>0.){
                    nominal=std::min(nominal,probe_pressure);
                    if(first)base=nominal;
                }
'''+k)
    k='                    if(x.proof&&x.age>2.5)v=std::min(0.,v);'
    return once(s,k,'''                    if(probing && probe_pressure>0. && v<0.)
                        v=std::max(-.070,(normal_goal-sense)*.163/(tau*stiff[k]));
'''+k)

def light(s):
    k='        if(mode==5 && release.station>=0){\n            const double room=planned_extent'
    s=once(s,k,'''        tripod::probe_pressure=0.;
        if(mode==5 && flat && release.armed && attained()){
            // Estimate effective tangential leverage at the actual held
            // grip. This is only a pressure command, never a grip credit.
            const auto& e=reg.model;
            const double moment=std::max(0.,e.twist-3.*reference.sm);
            const double efficiency=std::clamp(moment/(.003*tripod::radius*
                        std::max(1.,tripod::avg(e.normal))),tripod::mu,1.);
            tripod::probe_pressure=1.12*service()/(.003*tripod::radius*efficiency);
        }
'''+k)
    return s

def weakest(s):
    # Mean leverage can be dominated by just one facet. Reserve enough
    # normal pressure to transmit the service moment on the limiting digit.
    k='''            const double efficiency=std::clamp(moment/(.003*tripod::radius*
                        std::max(1.,tripod::avg(e.normal))),tripod::mu,1.);'''
    return once(s,k,'''            double leverage=moment/(.003*tripod::radius*std::max(1.,tripod::avg(e.normal)));
            for(int k=0;k<3;++k)
                leverage=std::min(leverage,e.side[k]/std::max(1.,e.normal[k]));
            const double efficiency=std::clamp(leverage,tripod::mu,1.);''')

def measured_support(s):
    # Only request extra squeeze when the measured pulse no longer
    # transmits the verification load. No timing, outcome or case branch.
    k='        if(mode==5 && release.station>=0){\n            const double room=planned_extent'
    s=once(s,k,'        const double held_pressure=tripod::probe_pressure;\n'+k)
    k='                load_report=reg.update(rcv);'
    return once(s,k,'''                if(mode==5 && test.active && held_pressure>0. && age<=transfer_j::duration){
                    const double target=service()*(1.+.20/transfer_j::stroke);
                    const double reaction=packet.moment-reference.ref_m;
                    const double deficit=std::clamp(1.-reaction/target,0.,1.);
                    const double light=.55/(.003*tripod::radius*tripod::mu);
                    tripod::probe_pressure=std::min(light,held_pressure+deficit*std::max(0.,light-held_pressure));
                }
'''+k)

def efficiency(s):
    # Re-estimate the pressure needed at this grip from the measured
    # torque per radial load. Regularize the inverse at the noise floor.
    i=s.index('                    const double deficit=std::clamp(1.-reaction/target')
    e=s.index('\n                }',i)
    return s[:i]+'''                    const double smooth=.55/(.003*tripod::radius*tripod::mu);
                    const double available=std::max(3.*reference.sm,reaction);
                    const double estimate=tripod::avg(reg.model.normal)*target/available;
                    tripod::probe_pressure=std::min(smooth,std::max(held_pressure,estimate));'''+s[e:]
