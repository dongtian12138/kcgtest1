"""Repurpose the existing fast wrist window when limiting commanded
velocity. The detector and the separate proof see exactly their original
wrench samples. No override of an alarm. No internal contact readings."""
from 指令 import once
def project(s):
    key='''                    const double room=high_effort?0.:recovery*std::min(transfer_room,
                        std::clamp((tripod::limit-tripod::max3(reg.model.risk))/(tripod::limit-26.2),0.,1.));'''
    return once(s,key,'''                    // The 45 ms load estimate can miss the start of
                    // a torque rise. Allocate only its *missing* tangential
                    // component to the three pads before limiting speed.
                    // This cannot make the existing speed envelope larger.
                    double expected=tripod::max3(reg.model.risk);
                    if(tripod::recontact && touch.useful && !touch.lost &&
                       !reg.active && !bridge.bad && recent_packets>=6){
                        const double rise=fast-(packet.moment-reference.ref_m)-3.*reference.sm;
                        const double extra=std::max(0.,rise)/(.003*tripod::radius);
                        for(int h=0;h<3;h++){
                            const double base=reg.model.risk[h];
                            const double y=std::max(0.,reg.model.side[h]);
                            expected=std::max(expected,std::sqrt(base*base+extra*(2.*y+extra)));
                        }
                    }
                    const double room=high_effort?0.:recovery*std::min(transfer_room,
                        std::clamp((tripod::limit-expected)/(tripod::limit-26.2),0.,1.));''')
