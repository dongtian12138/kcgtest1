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
