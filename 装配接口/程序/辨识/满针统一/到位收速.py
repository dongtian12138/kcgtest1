"""The six-sample wrist stream limits the drive command. The preserved
twelve-sample decision uses its own physical evidence with no fast-path
permission. Position, cable, pressure and withdrawal limits are unchanged."""
from 指令 import once
def contact_stage(s):
    from 整段旋进 import swivel
    from 三指分担 import equalize
    s=equalize(swivel(s))
    k='                    if(flat && support && touch.useful && !touch.lost && !bridge.bad){'
    # The open-hand gauge predicts compression only. It cannot authorize
    # any part of release. Before that point use the unloaded centering servo.
    return once(s,k,'''                    if(flat && support && touch.useful && !touch.lost && !bridge.bad &&
                       mark.advance>=14.605-7.85){''')

def cutover(s):
    s=contact_stage(s)
    k='''                    const double room=std::clamp((tripod::limit-tripod::max3(reg.model.risk))/
                                               (tripod::limit-26.2),0.,1.);'''
    return once(s,k,'''                    const bool coast=recent_packets>=6 && recent_sum/6.>required_moment();
                    const double room=coast?0.:std::clamp((tripod::limit-tripod::max3(reg.model.risk))/
                                               (tripod::limit-26.2),0.,1.);''')

def relax(s):
    s=contact_stage(s)
    k='            }else if(mode!=0)throw std::runtime_error("unknown action");'
    s=once(s,k,'''            }else if(consolidate && !reg.active && !bridge.bad){
                // Return at most two encoder ticks of stored wrist twist.
                // No additional progress or proof is credited on this hold.
                const double actual=(sensor.measured[5]-a.bias[5])*.001-reference.ref_m;
                const double high=std::min(actual,packet.moment-reference.ref_m);
                const double rate=std::clamp((high-service())/(fixture_reference-service()),0.,1.);
                const double budget=.20*rad;
                a.goal[5]=std::min(start[5]+budget,a.goal[5]+dt*(budget/.045)*rate);
'''+k)
    return once(s,'            if(mode!=0){','            if(mode!=0||(consolidate&&!reg.active&&!bridge.bad)){')

def discharge(s):
    # Keep the same two-tick displacement bound as relax. The available
    # speed is the nominal quintic peak already scheduled on the previous
    # forward stroke. Stop winding off as soon as measured torque falls.
    s=relax(s)
    k='                a.goal[5]=std::min(start[5]+budget,a.goal[5]+dt*(budget/.045)*rate);'
    return once(s,k,'''                const double* stroke=table+COL*release.station;
                const double vmax=1.875*stroke[2]*rad/stroke[1];
                a.goal[5]=std::min(start[5]+budget,a.goal[5]+dt*vmax*rate);''')

def purchase(s):
    # Unwinding the wrist removes torque even on a very good grip.
    # Use only the preceding measured resistance of the *same* unopened
    # grasp to initialise the low-amplitude test. A loss of transmission
    # during that test still demands a fresh measurement and rejection.
    k='''            const auto& e=reg.model;
            const double moment=std::max(0.,e.twist-3.*reference.sm);
            const double efficiency=std::clamp(moment/(.003*tripod::radius*
                        std::max(1.,tripod::avg(e.normal))),tripod::mu,1.);'''
    return once(s,k,'''            const double moment=std::max(0.,approach_window.crest-3.*reference.sm);
            const double efficiency=std::clamp(moment/(.003*tripod::radius*19.6),tripod::mu,1.);''')

def recapture(s):
    return purchase(discharge(s))

def start_light(s):
    # A stationary contact or return through backlash has no meaningful
    # torque-to-pressure ratio. Use a bounded command for the entire
    # test instead of increasing it to counter a low initial torque.
    k='                if(mode==5 && test.active && held_pressure>0. && age<=transfer_j::duration){'
    i=s.index(k);j=s.index('                load_report=reg.update(rcv);',i)
    return s[:i]+s[j:]

def proof_fixed(s):
    return start_light(recapture(s))

def excited(s):
    # Gate the measured efficiency calculation on resolved, loaded
    # forward motion of this probe. Do not interpret backlash as low gain.
    s=recapture(s)
    k='                if(mode==5 && test.active && held_pressure>0. && age<=transfer_j::duration){'
    return once(s,k,'''                if(mode==5 && test.active && held_pressure>0. && age<=transfer_j::duration &&
                   test.n>=24 && test.start-packet.roll>=.20-1.e-8 && pulse_window.crest>service()){''')

def pulse_speed(s):
    # Match the grip request to the prescribed test speed. Start and end
    # with the elastic pressure, rising to the smooth-land service load at
    # the peak of the existing quintic. No work or force credit is assumed.
    s=recapture(s)
    i=s.index('                    const double target=service()*(1.+.20/transfer_j::stroke);')
    j=s.index('\n                }',i)
    return s[:i]+'''                    const double u=std::clamp(age/transfer_j::move_s,0.,1.);
                    const double share=16.*u*u*(1.-u)*(1.-u);
                    const double smooth=.55/(.003*tripod::radius*tripod::mu);
                    tripod::probe_pressure=held_pressure+share*(smooth-held_pressure);'''+s[j:]

def work_budget(s):
    # Request only the mean resisting torque needed over the remaining
    # sensor-resolved arc. Include the two-tick quantisation allowance.
    # Saturate at the same smooth-surface load. Neither the work test nor
    # its sampling is part of this change.
    s=excited(s)
    k='                    const double target=service()*(1.+.20/transfer_j::stroke);'
    return once(s,k,'''                    const double arc=std::clamp(test.start-packet.roll,0.,transfer_j::stroke);
                    const double todo=service()*(transfer_j::stroke+.20)-test.work/rad;
                    const double target=std::clamp(todo/std::max(.20,transfer_j::stroke-arc),0.,fixture_reference);''')
