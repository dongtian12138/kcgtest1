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

def before_seated(s):
    """Classify pressure transfer at the grip level. Use measured
    motor/wrist behavior in this grip only, forgetting it on re-opening."""
    s=retain(s)
    s=once(s,'        double shared_room=1.;',
             '        double shared_room=1.;\n        bool unsettled_grip=false;')
    return once(s,'''                    const double room=high_effort?0.:recovery*std::min(shared_room,''',
     '''                    // A premature release of the brake *before*
                    // the first sustained working moment identifies an
                    // uneven purchase. Keep that observation for this
                    // grasp. A later torque peak alone is not evidence
                    // that the load has redistributed safely.
                    if(shared_room<transfer_room && curve.maximum<service())
                        unsettled_grip=true;
                    const double available=unsettled_grip?shared_room:transfer_room;
                    const double room=high_effort?0.:recovery*std::min(available,''')

def crossing(s):
    # On crossing the nominal seal position the previous low-load
    # motion cannot establish pressurized support. Detect it directly
    # from two rim readings; the contact decision is still independent.
    k='                    if(shared_room<transfer_room && curve.maximum<service())'
    return once(before_seated(s),k,'''                    if(measured>=compression && measured-mark.increment<compression &&
                       shared_room<transfer_room && curve.maximum<service())''')

def working(s):
    """Identify a loaded transfer with the *same* torque reference
    on both time scales. No delay for a hand still taking up slack."""
    a='''                    if(fast>packet.moment-reference.ref_m+3.*reference.sm)
                        shared_room=std::min(shared_room,transfer_room);
                    else shared_room=transfer_room;
                    // A premature release of the brake *before*
                    // the first sustained working moment identifies an
                    // uneven purchase. Keep that observation for this
                    // grasp. A later torque peak alone is not evidence
                    // that the load has redistributed safely.
                    if(measured>=compression && measured-mark.increment<compression &&
                       shared_room<transfer_room && curve.maximum<service())
                        unsettled_grip=true;
                    const double available=unsettled_grip?shared_room:transfer_room;
                    const double room=high_effort?0.:recovery*std::min(available,'''
    return once(s,a,'''                    const bool rising=fast>packet.moment-reference.ref_m+3.*reference.sm;
                    // On the first crossing, retain a transfer only when
                    // the fast torque already carries the working load
                    // but its 100 ms mean has never sustained that load.
                    if(measured>=compression && measured-mark.increment<compression &&
                       transfer_room<1. && rising && fast>service() && curve.maximum<service())
                        unsettled_grip=true;
                    shared_room=unsettled_grip && rising ?
                        std::min(shared_room,transfer_room):transfer_room;
                    const double room=high_effort?0.:recovery*std::min(shared_room,''')
