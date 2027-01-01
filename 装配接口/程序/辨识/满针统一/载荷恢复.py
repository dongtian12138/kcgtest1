"""Deal with a stale filtered torque only during a forward grip.
Keep the old sustained-load, re-grip, proof, and safety tests. If current
wrist torque AND the three individual contacts already show recovery,
freeze the wrist instead of treating an earlier dip as present loss.
No release until a full new set of 24 common-load packets is present.
"""
from 指令 import once

def synchronized(src):
    k='        bool high_effort=false;'
    src=once(src,k,k+'''
        int fresh_share=0;
        bool reacquiring=false;''')
    k='                    double service,double noise,bool met){'
    src=once(src,k,'''                    double service,double noise,bool met,
                    double recent,int& coherent,bool& renew){''')
    k='            positive=share && observed>service?positive+1:0;'
    src=once(src,k,k+'''
            coherent=share?coherent+1:0;
            if(positive>=24)renew=false;''')
    k='            if(falling>=24 && !met)lost=true;'
    src=once(src,k,'''            if(falling>=24 && !met){
                // Compare the slow history with six newly received raw
                // packets. A torque spike alone never preserves purchase.
                if(coherent>=6 && recent>std::max(cone,service))renew=true;
                else lost=true;
            }''')
    k='                         3.*reference.sm/(tripod::radius*.001),attained());'
    src=once(src,k,'''                         3.*reference.sm/(tripod::radius*.001),attained(),
                         recent_packets>=6?recent_sum/6.:0.,fresh_share,reacquiring);''')
    k='                    const double room=high_effort?0.:std::min(transfer_room,'
    src=once(src,k,'''                    // Do not wind up while a stale low packet is in dispute.
                    // The usual braking and overload paths remain active.
                    const bool paused=reacquiring && touch.falling>=24;
                    const double room=(high_effort || paused)?0.:std::min(transfer_room,''')
    k='            release.armed=!touch.lost&&!redistributed&&close&&rotation>0.&&(zone_original||zone_estimate)&&'
    return once(src,k,k.replace('!touch.lost','!touch.lost&&!reacquiring'))

def gradual(src):
    """Use the continuous support interval as the wrist restart ramp.
    There is no forward velocity while the slow evidence is low. The
    complete 24 packet retest remains required before any release.
    """
    cold=synchronized(src)
    k='''                    const bool paused=reacquiring && touch.falling>=24;
                    const double room=(high_effort || paused)?0.:std::min(transfer_room,'''
    return once(cold,k,'''                    const double recovery=reacquiring?smooth(touch.positive/24.):1.;
                    const double room=high_effort?0.:recovery*std::min(transfer_room,''')

def settle(src):
    """Allow the filtered fingers to catch up at zero commanded drive.
    A fast torque recovery can enter a stationary check. It cannot
    enable a forward motion until the latest six pad reports agree.
    No motion or opening permission may survive an unverified timeout.
    """
    s=once(src,'        int fresh_share=0;', '        int fresh_share=0,renew_ticks=0;')
    k='''                // Compare the slow history with six newly received raw
                // packets. A torque spike alone never preserves purchase.
                if(coherent>=6 && recent>std::max(cone,service))renew=true;
                else lost=true;'''
    s=once(s,k,'''                // The two sensor paths have different response times.
                // Hold still while verifying a recent torque recovery.
                if(!lost && recent>std::max(cone,service))renew=true;
                else lost=true;''')
    k='                         recent_packets>=6?recent_sum/6.:0.,fresh_share,reacquiring);'
    s=once(s,k,k+'''
                if(delivered){
                    renew_ticks=reacquiring?renew_ticks+1:0;
                    // At most one window of sensor delay and one for
                    // the new sustained measurement. No repeated drive.
                    if(renew_ticks>=2*24)touch.lost=true;
                }''')
    k='                    const double recovery=reacquiring?smooth(touch.positive/24.):1.;'
    s=once(s,k,'''                    const double recovery=!reacquiring?1.:
                        (fresh_share>=6 && !touch.lost?smooth(touch.positive/24.):0.);''')
    k='                tripod::braced=mode==6 && flat && touch.useful && !touch.lost &&'
    s=once(s,k,k+'''
                                (!reacquiring || fresh_share>=6) &&''')
    k='                    const double change=velocity*tripod::dt*transfer_room;'
    return once(s,k,'''                    const double change=reacquiring && fresh_share<6 ? 0.:
                                        velocity*tripod::dt*transfer_room;''')

def tactile(src):
    """Use one compression-state decision for both the low-load
    acquisition and stationary reassessment. Two quantised axial readings
    can contribute at most half a tick apiece to their difference. This
    accounts for axial rounding only, not pad flexion or a sensor bias.
    """
    k='            std::min(measured,measured-mark.increment)>=compression;'
    s=once(src,k,'''            std::min(measured,measured-mark.increment)>=compression+trial.quant;''')
    k='                         recent_packets>=6?recent_sum/6.:0.,fresh_share,reacquiring);'
    return once(s,k,'''                         tripod::recontact && recent_packets>=6?recent_sum/6.:0.,
                         fresh_share,reacquiring);''')
