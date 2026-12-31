"""Trial single-input change: use the rising torsional component in the
same load cone for advance. The independent hand protection remains
unchanged. No true contact force, scene labels or phase-specific targets.
"""
from 指令 import once
def forecast(s,method):
    if 'const bool lead_observed='not in s:
        from 起扣柔顺 import acquired
        s=acquired(s)
    key='''                    const double room=excess>0.?0.:std::clamp((tripod::limit-tripod::max3(reg.model.risk))/
                                               (tripod::limit-26.2),0.,1.);'''
    # The shear estimate contains a 45-ms filtered common moment.
    # Replace that component alone by the excess resolved over the
    # combined zero noise. The raw negative half-cycle never adds load.
    adjust='''                    const auto& grip=reg.model;
                    double forecast=tripod::max3(grip.risk);
                    if(recent_packets>0){
                        const double noise=3.*std::hypot(reference.sm,reference.sm);
                        const double rho=short_load[(recent_packets-1)%6]-(packet.moment-reference.ref_m);
                        const double rise=std::max(0.,rho-noise)/(.003*tripod::radius);
                        if(rise>0.)for(int k=0;k<3;k++){
                            const double Y=grip.side[k];
                            const double d2=rise*(2.*Y+rise);
                            if(d2>0.)forecast=std::max(forecast,std::sqrt(grip.risk[k]*grip.risk[k]+d2));
                        }
                    }
                    const double room=excess>0.?0.:std::clamp((tripod::limit-forecast)/
                                               (tripod::limit-26.2),0.,1.);'''
    if method=='fast_share':return once(s,key,adjust)
    raise KeyError(method)

def elastic(s):
    """Share the existing wrist recoil allowance with the force law.
    Rate-limited, no additional reset or pulse. Never reapply a force
    excursion while the grip is still loaded.
    """
    from 换握保持 import committed
    s=committed(s)
    k='                if(support && tripod::flat_finish){'
    # There is only one positive sector. The true commanded angular
    # rate, including the unloading displacement, drives the lead feed.
    t=s.index('                const double requested_rate=')
    s=s[:t]+once(s[t:],k,'                const double before_return=returned;\n'+k)
    k='''                        returned=std::min(.20,returned+dt*yield);
                    }'''
    s=once(s,k,'''                        returned=std::min(.20,returned+dt*yield);
                    }else if(excess<=0. && room<1. && !reg.active && !bridge.bad &&
                       !touch.lost && brake_start<0. && tripod::min3(bridge.smooth)>bridge.band()){
                        const double buffer=std::min(.20,.045*transport);
                        const double target=std::min(rotation,(1.-room)*buffer);
                        const double yield=std::clamp((target-returned)/.045,0.,transport);
                        returned+=dt*yield;
                    }''')
    k='                turning_speed=speed;'
    return once(s,k,'''                speed-=(returned-before_return)/dt;
'''+k)

def per_digit(s):
    # Limit the finger supplying excess torque directly. Only the grip
    # request changes. The unsmoothed bridge, emergency and release votes
    # still see exactly what the original supervisor would see.
    from 换握保持 import committed
    s=committed(s)
    i=s.index('                // When the drive throttles, scale the actual positive')
    j=s.index('                // Normal clearance trajectory only,',i)
    return s[:i]+'''                if(!reg.active){
                    // Share only a *rising* torsional load. Project the
                    // change into each measured resultant separately.
                    const double pulse=sensor.measured[5]-a.bias[5]-f[5];
                    const double noise=3000.*std::hypot(reference.sm,reference.sm);
                    const double rise=std::max(0.,pulse-noise)/(3.*tripod::radius);
                    for(int k=0;k<3;k++){
                        const double old=previous_command[k];
                        double next=load_report.act[k];
                        if(next>old && drive_fraction<1.)
                            next=old+drive_fraction*(next-old);
                        if(mode==6 && support && flat && !bridge.bad && rise>0.){
                            const auto& e=reg.model;
                            const double dy=rise*(2.*e.side[k]+rise);
                            const double projected=std::sqrt(e.risk[k]*e.risk[k]+std::max(0.,dy));
                            if(dy>0. && projected>26.2){
                                // Convert excess force to elastic travel.
                                // Never open faster than the original speed.
                                const double movement=.16282*(projected-26.2)/reg.stiff[k];
                                const double release=std::min(.12,movement/.009);
                                const double rest=.545-(k==1?.095:0.);
                                next=std::min(next,std::max(rest,old-tripod::dt*release));
                            }
                        }
                        load_report.act[k]=next;
                    }
                }
''' +s[j:]

def planar_relief(s):
    """Exchange the turning-speed weighted differential for a common
    reaction-force law. It also permits the loaded digit to yield when
    the commanded turn is already zero. Never use a contact-truth axis."""
    from 换握保持 import committed
    s=committed(s)
    i=s.index('                    if(flat && support && touch.useful && !touch.lost && !bridge.bad &&')
    j=s.index('                        // Keep the unloaded reference.',i)
    assert 'const double lift='in s[i:j] and j-i<1850
    return s[:i]+'''                    if(flat && support && !bridge.bad &&
                       tripod::min3(bridge.smooth)>bridge.band() &&
                       tripod::max3(reg.model.risk)>26.2){
                        const auto& e=reg.model;
                        tripod::V correction{};
                        for(int h=0;h<3;++h){
                            const double load=e.risk[h];
                            if(load<=26.2)continue;
                            const auto F=tripod::sum(tripod::scale(e.normal[h],tripod::n[h]),
                                                     tripod::scale(e.side[h],tripod::t[h]));
                            correction=tripod::sum(correction,tripod::scale((load-26.2)/load,F));
                        }
                        const auto axes=tripod::apply(tripod::rot(sensor.q),
                                  tripod::apply(tripod::rot(channel.offset),correction,true));
                        const double lift=.45*axes[k];
'''+s[j:]
