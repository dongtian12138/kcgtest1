"""Hold speed reductions due to an actual transfer until the fast wrist
sample is no longer ahead of the filtered estimate. No timers or changed
alarm. Avoid pumping the drive while three loads are still moving."""
from 指令 import once
def retain(s):
    s=once(s,'        int recent_packets=0;','''        int recent_packets=0;
        double shared_room=1.;''')
    k='''                    const double room=high_effort?0.:recovery*std::min(transfer_room,
                        std::clamp((tripod::limit-expected)/(tripod::limit-26.2),0.,1.));'''
    return once(s,k,'''                    // The bridge transient can clear in a few packets,
                    // even while a rising wrist torque is not yet seen
                    // by the 45 ms estimate. Do not restore full speed
                    // until the two observed moments have caught up.
                    if(fast>packet.moment-reference.ref_m+3.*reference.sm)
                        shared_room=std::min(shared_room,transfer_room);
                    else shared_room=transfer_room;
                    const double room=high_effort?0.:recovery*std::min(shared_room,
                        std::clamp((tripod::limit-expected)/(tripod::limit-26.2),0.,1.));''')

def before_drive(s):
    # At established load, holding back the drive can disrupt a
    # productive rolling contact. Only delay the initial acceleration.
    return once(retain(s),
        '                    if(fast>packet.moment-reference.ref_m+3.*reference.sm)',
        '''                    if(curve.maximum<service() &&
                       fast>packet.moment-reference.ref_m+3.*reference.sm)''')
