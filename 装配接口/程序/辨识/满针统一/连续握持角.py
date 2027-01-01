"""Use the angular span of actual shared traction to plan the next grasp.

Short bridge excursions still control reflexes. They are not sufficient to
predict where sustained torque will be available after opening. There is
no access to connector angle, contacts, case label or achieved depth here.
"""
from 指令 import once
def choose(s,end_on_loss=True):
    k='        int positive=0,falling=0,probe_ticks=0;'
    s=once(s,k,k+'''
        double support_from=0.,span_max=0.,last_roll=0.;
        bool sampled_roll=false;
        // One land pitch with allowance for both 0.10 deg encoder readings.
        bool reliable()const{return span_max>=(1.98+.20)*rad-1.e-10;}''')
    k='            positive=share && observed>service?positive+1:0;'
    s=once(s,k,k+'''
            if(positive==1)support_from=roll;
            if(positive>=24)span_max=std::max(span_max,support_from-roll);
            last_roll=roll;sampled_roll=true;''')
    if end_on_loss:
        k='            if(falling>=24 && !met)lost=true;'
        s=once(s,k,k+'''
            // After an established purchase a complete pitch without
            // three-pad support ends this attempt. Do not authorize an
            // opening from a brief motion or reuse the prior proof.
            if(useful && reliable() && !met && wrist-roll>=(1.98+.20)*rad)
                lost=true;''')
    k='''                    if(touch.useful){
                        const double saved=(touch.wrist-channel.center)/rad;
                        const double full=360./8.;
                        prefer=saved+full*std::floor((hi-saved)/full);
                    }else if(prefer>hi)prefer=prev-.25*spacing;'''
    s=once(s,k,'''                    if(touch.useful && touch.reliable()){
                        const double saved=(touch.wrist-channel.center)/rad;
                        const double full=360./8.;
                        prefer=saved+full*std::floor((hi-saved)/full);
                    }else{
                        // Eight lands and three fingers. Choose the centre
                        // of a *different* three-point arrangement. Use the
                        // last loaded roll, not the angle after springback.
                        const double alt=(touch.sampled_roll?(touch.last_roll-channel.center)/rad:now)+.5*spacing;
                        prefer=alt+spacing*std::floor((hi-alt)/spacing);
                    }''')
    # Only the measured return length can change the motion duration.
    return once(s,'if(mode==3 && engaged && r[7]>0. && mark.high && touch.useful && channel.valid){',
                 'if(mode==3 && engaged && r[7]>0. && mark.high && (touch.useful||clamp.challenge.active) && channel.valid){')

def entered(s):
    # The three-bridge damper is a compression control, not an indicator
    # of useful torque. Apply it to a grip whose preceding rim observation
    # already reached the nominal seal approach. Keep the transport reflex
    # and all of the independent original protection on earlier approaches.
    k='                    transfer_room=std::clamp(2.-swing/band,0.,1.);'
    return once(s,k,'''                    // A rim observation, latched while open for
                    // this whole stroke. Do not infer compression from
                    // accumulated wrist degrees or unobserved shell depth.
                    if(mark.advance>=14.605-7.85)
                        transfer_room=std::clamp(2.-swing/band,0.,1.);''')

def wind(s):
    # When just one resolved interval accounts for the entire supporting
    # roll (apart from a subpitch take-up), the unloaded grasp should lead
    # its last loaded position by the observed take-up. If motion outside
    # that interval is too large to identify, keep the ordinary regrasp.
    k='''                        const double saved=(touch.wrist-channel.center)/rad;
                        const double full=360./8.;
                        prefer=saved+full*std::floor((hi-saved)/full);'''
    return once(s,k,'''                        double saved=(touch.wrist-channel.center)/rad;
                        const double takeup=prev-saved-touch.span_max/rad;
                        if(touch.lost && takeup>.20 && takeup<1.98+.20)
                            saved+=takeup;
                        const double full=360./8.;
                        prefer=saved+full*std::floor((hi-saved)/full);''')

def recovery(s):
    # A drop in resistance is not permission to accelerate through a
    # weak remaining contact. Bound re-engagement power by the existing
    # light proof at nominal rate. The original angular and effort limits
    # as well as the loss veto remain in effect.
    k='''                    const double room=high_effort?0.:std::min(transfer_room,
                        std::clamp((tripod::limit-tripod::max3(reg.model.risk))/(tripod::limit-26.2),0.,1.));'''
    return once(s,k,'''                    const double slow=packet.moment-reference.ref_m;
                    const bool dip=recent_packets>=6 && recent_sum/6.+3.*std::hypot(reference.sm,reference.sm)<slow;
                    if(touch.useful && !touch.lost && (dip || touch.positive<24))
                        transfer_room=std::min(transfer_room,service()/std::max(service(),approach_window.crest));
'''+k)
