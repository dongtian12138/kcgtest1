"""Short ungraded comparisons. No manipulation of a sensor, clearance
screen, proof clock, alarm path or contact law. All rates are computed
from ordinary packets. Each alternative starts from the same control."""
from 指令 import once
def regulate(s,mode):
    if mode=='torque_yield':
        # Rapid mechanical compliance is independent of the complete
        # qualification record. Keep the existing stroke and rate limits.
        return once(s,"""                        const double yield=transport*std::clamp((excess-width-deficit)/(4.*width),0.,1.);""",
        """                        // Do not use the accumulated proof deficit
                        // to keep turning against a fresh excessive load.
                        const double resistance=unresolved_drive && repeated_support &&
                            !mark.reject && measured>=compression ? excess : excess-width-deficit;
                        const double yield=transport*std::clamp(resistance/(4.*width),0.,1.);""")
    if mode=='resultant_share':
        src=regulate(s,'tangent_equal')
        start=src.index('                            // Form the two independent errors')
        end=src.index('                            const double alpha=',start)
        return src[:start]+"""                            // Linearize total load squared in tangential
                            // effort while preserving the transmitted sum.
                            // At equal loads all three changes are zero.
                            const double sq=tripod::dot(e.risk,e.risk)/3.;
                            const double mean=std::max(tripod::avg(e.side),
                                service()/(.003*tripod::radius));
                            tripod::V excess{};
                            for(int h=0;h<3;++h){
                                const double correction=(e.risk[h]*e.risk[h]-sq)/(2.*mean);
                                excess=tripod::sum(excess,tripod::scale(
                                    (2./3.)*correction,tripod::t[h]));
                            }
"""+src[end:]
    if mode=='tangent_equal':
        # Equalize only the torque per digit, not all the normal loads.
        source=regulate(s,'lateral_release')
        start=source.index('                            // At low common speed, replace velocity')
        end=source.index('                            const double alpha=',start)
        return source[:start]+"""                            // Form the two independent errors at fixed
                            // net operating torque. The tangent triad has
                            // Gram matrix 1.5 I in the horizontal plane.
                            tripod::V excess{};
                            for(int h=0;h<3;++h)
                                excess=tripod::sum(excess,tripod::scale(
                                     (2./3.)*(e.side[h]-tripod::avg(e.side)),tripod::t[h]));
"""+source[end:]
    if mode=='lateral_release':
        # Three support forces already use the working allowance. Let
        # the hand yield towards the excess reaction measured at a pad.
        # Dampen the change through the normal grip working interval.
        old='''                        const double lift=-(2./3.)*rad*turning_speed*tripod::radius*inertial[k];'''
        return once(s,old,'''                        double lift=-(2./3.)*rad*turning_speed*tripod::radius*inertial[k];
                        if(unresolved_drive && repeated_support && !mark.reject &&
                           measured>=compression && tripod::avg(e.risk)>26.2){
                            // At low common speed, replace velocity sharing
                            // by the existing lateral admittance to excess
                            // pad forces. Three identical shares cancel.
                            tripod::V excess{};
                            for(int h=0;h<3;++h)if(e.risk[h]>27.6){
                                const auto F=tripod::sum(tripod::scale(e.normal[h],tripod::n[h]),
                                                        tripod::scale(e.side[h],tripod::t[h]));
                                excess=tripod::sum(excess,tripod::scale(1.-27.6/e.risk[h],F));
                            }
                            const double alpha=std::clamp((tripod::avg(e.risk)-26.2)/(27.6-26.2),0.,1.);
                            const auto velocity=tripod::apply(tripod::rot(sensor.q),
                                  tripod::apply(tripod::rot(channel.offset),excess,true));
                            lift+=alpha*(.45*velocity[k]-lift);
                        }''')
    assert mode=='approach_slow'
    # Keep 100 ms response headroom when the observed torque is already
    # within the last uncertainty interval of the nominal load.
    old='''                    const double room=high_effort?0.:recovery*std::min(shared_room,
                        std::clamp((tripod::limit-expected)/(tripod::limit-26.2),0.,1.));'''
    return once(s,old,'''                    double room=high_effort?0.:recovery*std::min(shared_room,
                        std::clamp((tripod::limit-expected)/(tripod::limit-26.2),0.,1.));
                    if(unresolved_drive && repeated_support && measured>=compression &&
                       touch.useful && !touch.lost && !mark.reject && !reg.active && !bridge.bad){
                        // Ease the last part of a high-load approach. Bound
                        // incremental roll, never the measured working torque.
                        const double width=required_moment()-fixture_reference;
                        room*=std::clamp((required_moment()-fast)/(2.*width),0.,1.);
                    }''')
