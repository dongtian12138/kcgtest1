"""One torque admittance across final turn and hold. Anticipate
the filtered wrist response without granting any release evidence."""
from 指令 import once

def pace(s,kind):
    # Start from the locked production path, not any latency harness.
    k='        double brake_start=-1.;'
    s=once(s,k,k+'\n        double returned=0.;')
    k='''                    const double room=std::clamp((tripod::limit-tripod::max3(reg.model.risk))/
                                               (tripod::limit-26.2),0.,1.);'''
    assert kind in ('yield_roll','anticipate_roll','rate_roll')
    sample='recent_sum/6.'
    if kind=='anticipate_roll':
        sample='std::max(recent_sum/6.,short_load[(recent_packets-1)%6]-3.*reference.sm)'
    s=once(s,k,'''                    // A fast load excursion can reduce forward movement
                    // immediately. The independent filtered test still
                    // needs the original 12 observations.
                    const double fast=recent_packets>=6?'''+sample+''':0.;
                    const double excess=fast-required_moment();
                    const double room=excess>0.?0.:std::clamp((tripod::limit-tripod::max3(reg.model.risk))/
                                               (tripod::limit-26.2),0.,1.);
                    if(excess>0. && touch.useful && !touch.lost && !reg.active && !bridge.bad){
                        const double yield=std::min(transport,1000.*last_unload[8]*excess);
                        returned=std::min(.20,returned+dt*yield);
                    }''')
    k='                a.goal[5]=start[5]-rad*r[2]*ramp;'
    s=once(s,k,k+'\n                if(returned>0.)a.goal[5]+=returned*rad;')
    k='                const double budget=.20*rad;'
    s=once(s,k,'''                // Only the unused part of the same two encoder ticks.
                // No time, travel or work is added to the proof allowance.
                const double commanded=out[COL*release.station+16]*rad;
                const double moved=grasp_pose[5]-start[5];
                const double budget=std::clamp(.20*rad-(commanded-moved),0.,.20*rad);''')
    if kind=='rate_roll':
        s=once(s,'                const double vmax=1.875*stroke[2]*rad/stroke[1];',
                 '                const double vmax=std::min(.20/.045,1.875*stroke[2]/stroke[1])*rad;')
    return s

def continuous(s):
    # Bound both the pre-brake and hold velocity by the existing
    # slow loaded-stroke rate. The ramp to that velocity spans one
    # combined noise band, without a time-triggered wrist pulse.
    s=pace(s,'anticipate_roll')
    k='                        const double yield=std::min(transport,1000.*last_unload[8]*excess);'
    s=once(s,k,'''                        const double width=3.*std::hypot(reference.sm,reference.sm);
                        const double yield=transport*std::min(1.,excess/width);''')
    k='''                const double* stroke=table+COL*release.station;
                const double vmax=1.875*stroke[2]*rad/stroke[1];'''
    return once(s,k,'                const double vmax=transport*rad;')

def power_hold(s):
    # Preserve the slow recoil and both endpoint pressures. Weight the
    # excess pressure by relative rotational kinetic energy during the
    # unchanged proof, shortening the high-load interval on either side.
    s=continuous(s)
    k='                    tripod::probe_pressure=held_pressure+share*(smooth-held_pressure);'
    return once(s,k,'                    tripod::probe_pressure=held_pressure+share*share*(smooth-held_pressure);')

def torque_change(s):
    # The bridges do not directly resolve the transient side load.
    # If one pad must accept the entire unresolved wrench difference,
    # the extra tangential load is bounded by |dT| / r. Use this as
    # a speed prior in the compressed grip; never as a trip or a vote.
    s=power_hold(s)
    k='''                    const double room=excess>0.?0.:std::clamp((tripod::limit-tripod::max3(reg.model.risk))/
                                               (tripod::limit-26.2),0.,1.);'''
    return once(s,k,'''                    double transient=0.;
                    if(recent_packets && mark.advance>=14.605-7.85){
                        const double pulse=short_load[(recent_packets-1)%6];
                        const double slow=packet.moment-reference.ref_m;
                        const double noise=3.*std::hypot(reference.sm,reference.sm);
                        transient=std::max(0.,std::abs(pulse-slow)-noise)/(.001*tripod::radius);
                    }
                    const double room=excess>0.?0.:std::clamp((tripod::limit-tripod::max3(reg.model.risk)-transient)/
                                               (tripod::limit-26.2),0.,1.);''')
