"""Alternative ways to sustain a shared tangential load. No changes
to model, tripping, reserve tests, terminal proof or force measurements."""
from 指令 import once
def cushion(s):
    # Use the ordinary approach envelope only to the extent that every pad
    # carries measurable load beyond the smooth-cone estimate. No increase
    # in closure target. A loss of leverage restores the early retreat.
    k='                    const double allowance=(x.late||flat_finish)?26.2:27.6;'
    return once(s,k,'''                    double shared=0.;
                    if(turn && braced && flat_finish){
                        double spare=1.e9;
                        for(int h=0;h<3;++h)
                            spare=std::min(spare,e.side[h]-mu*e.normal[h]);
                        shared=std::clamp(spare/(.55/(.003*radius)),0.,1.);
                    }
                    const double allowance=(x.late||flat_finish)?
                        26.2+(27.6-26.2)*shared:27.6;''')

def equalize(s):
    # Orthogonal control. Use the same two lateral velocity differences
    # in the wrist plane, while the palm spreads the opposite digits.
    from 切向分配 import balance
    return balance(s)

def divided(s):
    # A positive swivel drives F1, negative F3. Share a single rate budget
    # with the slowed arm. Never spend the missing motion on a digit that
    # already limits the main drive. Control from last measured packet.
    k='''                    const double offset=d->ctrl[7]-palm0;
                    const double velocity=tripod::bound((aim-offset)/(4.*.045),transport*rad);'''
    return once(s,k,'''                    const double offset=d->ctrl[7]-60.*rad;
                    const double seek=tripod::bound((aim-offset)/(4.*.045),transport*rad);
                    const int lead=seek>0.?2:0;
                    const double room=std::clamp((tripod::limit-e.risk[lead])/(tripod::limit-26.2),0.,1.);
                    const double main=std::clamp((tripod::limit-tripod::max3(e.risk))/(tripod::limit-26.2),0.,1.);
                    const double extra=room<1.?std::max(0.,room-main):room;
                    const double velocity=tripod::bound(seek,extra*transport*rad);''')

def projected(s):
    # Project the two wrist-plane motions onto each pad's forward rate
    # interval. The palm differential has opposite signs on F1 and F3.
    # The middle finger is driven by wrist roll alone. A common 5.6 mm
    # lever is the larger of the two registered tangential Jacobians.
    k='''                    const double offset=d->ctrl[7]-palm0;
                    const double velocity=tripod::bound((aim-offset)/(4.*.045),transport*rad);'''
    return once(s,k,'''                    const double offset=d->ctrl[7]-60.*rad;
                    const double seek=tripod::bound((aim-offset)/(4.*.045),transport*rad);
                    const int lead=seek>0.?2:0;
                    auto room=[](double q){return std::clamp((tripod::limit-q)/(tripod::limit-26.2),0.,1.);};
                    const double main=room(tripod::max3(e.risk));
                    const double extra=std::min(main,std::max(0.,room(e.risk[lead])-main));
                    const double velocity=tripod::bound(seek,extra*transport*rad*tripod::radius/5.6);''')

def elastic(s):
    # Convert the measured non-radial load into a target for stored
    # finger torque without waiting for fast back-out. The full force
    # reserve, independent alert and thermal guards remain in charge.
    k='''                        const double z=e.axial_sum/3.;
                        const double gap=(.16282*19.6-.07803*z)/stiff[k];'''
    return once(s,k,'''                        const double z=e.axial_sum/3.;
                        const double keep=std::min(19.6,projected);
                        const double gap=(.16282*keep-.07803*z)/stiff[k];''')

def pitch_support(s):
    # With tangential load T/R, axial push Z and a positive effective
    # screw lever k, stationary combined effort requires Z = k*T/R^2.
    # Only a planning slope is used. It is not an online estimate of
    # thread friction and does not appear in any pass criterion.
    k='                    const double target=thrust*smooth(age/1.5);'
    return once(s,k,'''                    double assist=thrust;
                    if(flat && touch.useful && !touch.lost && clamp.high.n>=24){
                        constexpr double slope=7.62/(2.*3.141592653589793*20.);
                        constexpr double k=20.*(.12+slope)/(1.-.12*slope);
                        const double target_load=1000.*k*clamp.high.torque/
                                                 (tripod::radius*tripod::radius);
                        assist=std::clamp(target_load,thrust,std::max(thrust,r[13]));
                    }
                    const double target=assist*smooth(age/1.5);''')

def cone_header(s):
    # At the V land, a forward tangential load y requires at least
    # y/sin(beta+atan(mu)) of resultant grip force before axial load.
    # Use this as a lower bound on the requested early relief threshold
    # only. Never certify that any pad is on a V face. Keep both the
    # standard approach envelope and the independent alarms.
    k='                    const double allowance=(x.late||flat_finish)?26.2:27.6;'
    return once(s,k,'''                    double allowance=(x.late||flat_finish)?26.2:27.6;
                    if(turn && braced && flat_finish){
                        static const double a=.5*1.84*3.141592653589793/180.;
                        static const double flank=std::atan2(.355-24.*(1.-std::cos(a)),24.*std::sin(a));
                        static const double ratio=std::sin(flank+std::atan(mu));
                        allowance=std::clamp(e.side[k]/ratio,allowance,27.6);
                    }''')

def supported(s):
    # Retain the same planning reserve as normal_plan, based on the
    # common measured torque. A spike confined to one digit cannot by
    # itself command a larger preload. Keep the 19.6 N nominal closure,
    # standard upper approach envelope and the separate measured trips.
    s=cone_header(s)
    k='                        allowance=std::clamp(e.side[k]/ratio,allowance,27.6);'
    return once(s,k,'''                        const double duty=1.12*avg(e.side)/ratio;
                        allowance=std::clamp(duty,allowance,27.6);''')

def tripod_budget(s):
    # Compute the common force needed by the weakest loaded digit at
    # nominal closure (less the bridge resolution), projected into the
    # measured tangential direction. An isolated peak or a change of
    # phase on only one finger cannot increase the common allowance.
    k='                    const double allowance=(x.late||flat_finish)?26.2:27.6;'
    return once(s,k,'''                    double allowance=(x.late||flat_finish)?26.2:27.6;
                    if(turn && braced && flat_finish){
                        const double nominal_low=std::max(0.,19.6-bridge_uncertainty/.120);
                        const double matched=std::max(0.,min3(e.side));
                        allowance=std::clamp(std::hypot(nominal_low,matched),allowance,27.6);
                    }''')
