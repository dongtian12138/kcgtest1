"""A single, rate-limited return of the stored wrist command near
high moment. Physical torque and independent proof are unchanged."""
from 指令 import once

def settle(s,mode):
    # No change until the existing fast, measured ceiling is reached.
    # Reset this contact feedback on each new effort, not at low samples.
    k='        double returned=0.;'
    s=once(s,k,k+'\n        bool high_effort=false;')
    k='''                    const double excess=fast-required_moment();'''
    control='''                    const double excess=fast-required_moment();
                    if(excess>0. && touch.useful && !touch.lost && !reg.active && !bridge.bad)
                        high_effort=true;'''
    s=once(s,k,control)
    k='''                        const double width=3.*std::hypot(reference.sm,reference.sm);
                        const double yield=transport*std::min(1.,excess/width);
                        returned=std::min(.20,returned+dt*yield);'''
    if mode=='monotone_stop':
        # While the normal load is sustained, do not pay and recharge
        # the same elastic energy on alternating slow wrist observations.
        # Once the wrist unloads, end the stroke at its current target.
        s=once(s,k,'''                        const double width=3.*std::hypot(reference.sm,reference.sm);
                        const double yield=transport*std::clamp((excess-width)/(4.*width),0.,1.);
                        returned=std::min(.20,returned+dt*yield);''')
        k='                    const double room=excess>0.?0.:std::min(transfer_room,'
        s=once(s,k,'''                    const double room=high_effort?0.:std::min(transfer_room,''')
        k='                const bool finish=at_limit || (measured_start>=0. &&'
        s=once(s,k,'''                const bool finish=at_limit || (high_effort &&
                    recent_packets>=6 && recent_sum/6.<service()) || (measured_start>=0. &&''')
    elif mode=='moment_servo':
        # The signed proportional return uses a moment band derived from
        # the original stroke and the loaded speed over a 45 ms interval.
        s=once(s,k,'''                        const double width=3.*std::hypot(reference.sm,reference.sm);
                        const double K=transport/(fixture_reference*.045/transfer_j::move_s+4.*width);
                        const double yield=std::clamp(K*(excess-width),0.,transport);
                        returned=std::min(.20,returned+dt*yield);''')
        s=once(s,'                    const double room=excess>0.?0.:std::min(transfer_room,',
           '''                    const double guard=high_effort?
                        std::clamp(-excess/(.20*fixture_reference),0.,1.):1.;
                    const double room=excess>0.?0.:std::min(guard*transfer_room,''')
    else:raise KeyError(mode)
    return s
