"""One load budget across positive finger drive, roll and palm motion.
Only simultaneous unloading and loading above calibrated bridge noise
reduce it. It cannot add speed, change the emergency response, or vote.
"""
from 指令 import once
def budget(s):
    s=once(s,'            double drive_fraction=1.;','''            double drive_fraction=1.;
            double transfer_room=1.;''')
    k='''                    const double room=excess>0.?0.:std::clamp((tripod::limit-tripod::max3(reg.model.risk))/
                                               (tripod::limit-26.2),0.,1.);'''
    s=once(s,k,'''                    // Ignore common-mode digital excursions. A rising
                    // and a falling bridge together indicate redistribution.
                    const auto delta=tripod::sub(bridge.raw,bridge.smooth);
                    const double swing=std::min(tripod::max3(delta),-tripod::min3(delta));
                    const double band=std::max(.09,bridge.band());
                    transfer_room=1.-smooth((swing-band)/band);
                    const double room=excess>0.?0.:std::min(transfer_room,
                        std::clamp((tripod::limit-tripod::max3(reg.model.risk))/(tripod::limit-26.2),0.,1.));''')
    return once(s,'                    const double change=velocity*tripod::dt;',
                  '                    const double change=velocity*tripod::dt*transfer_room;')

def strain_release(s):
    # A persistent common-mode change is already regulated. When two
    # channels diverge above the digital band, discharge the increment
    # stored by the rising channel on the faster bridge time scale.
    # With v limited by the released joint speed and a 120 Nm/rad
    # elastic drive, the rule is a displacement command, not direct torque.
    s=budget(s)
    k='                load_report=reg.update(rcv);'
    return once(s,k,k+'''
                if(transfer_room<1. && !reg.active && !bridge.bad){
                    const auto swing=tripod::sub(bridge.raw,bridge.smooth);
                    for(int h=0;h<3;++h){
                        const double amount=std::max(0.,swing[h]-bridge.band());
                        if(amount<=0.)continue;
                        const double release=std::min(.12,.16282*(amount/.118)/(.009*reg.stiff[h]));
                        const double low=.545-(h==1?.095:0.);
                        load_report.act[h]=std::min(load_report.act[h],
                            std::max(low,previous_command[h]-release*tripod::dt));
                    }
                }''')

def slip_damper(s):
    # Work with measured bridge increments throughout the primary drive.
    # Opposing changes arise from a redistribution, the common component
    # also contains deliberate squeezing. A two-sample mean rejects one
    # noisy packet. A nonlinear arm gain is not necessary.
    s=strain_release(s)
    k='        double short_load[6]{},recent_sum=0.;'
    s=once(s,k,k+'''
        tripod::V prior_delta{},bridge_delta{};''')
    k='''                    const auto delta=tripod::sub(bridge.raw,bridge.smooth);
                    const double swing=std::min(tripod::max3(delta),-tripod::min3(delta));
                    const double band=std::max(.09,bridge.band());
                    transfer_room=1.-smooth((swing-band)/band);'''
    s=once(s,k,'''                    if(delivered){
                        const auto delta=tripod::sub(bridge.raw,bridge.smooth);
                        bridge_delta=tripod::scale(.5,tripod::sum(delta,prior_delta));
                        prior_delta=delta;
                    }
                    const double swing=std::min(tripod::max3(bridge_delta),-tripod::min3(bridge_delta));
                    const double band=bridge.band();
                    transfer_room=std::clamp(2.-swing/band,0.,1.);''')
    k='                    const auto swing=tripod::sub(bridge.raw,bridge.smooth);'
    return once(s,k,'                    const auto& swing=bridge_delta;')
