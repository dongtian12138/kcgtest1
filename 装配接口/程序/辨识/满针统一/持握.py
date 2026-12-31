"""Control-only changes to the regulator. Never change the sensor, limit,
trip, shaft current, holding test, material, or contact solver."""
from 指令 import once

def change_pinch(mode,src):
    if mode not in ('passive','spring_hold','preload','continue_grip','qualify','measured','brake'):return src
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
