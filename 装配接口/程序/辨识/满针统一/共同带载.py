"""Rate limit for acquisition of a loaded flank. No extra contacts,
sensor channels, motion budget, or credit in the acceptance test.
"""
from 指令 import once
def approach(src):
    a='''                    fraction=room*std::min(1.,test_rate/std::max(.001,requested_rate));
                    drive_fraction=scale_time*room;'''
    return once(src,a,'''                    // A wrist bin per time for a measured pressure
                    // change to pass the filter and the slow squeeze loop.
                    // Share must remain continuous for the same 24 packets
                    // as the hand's existing observation of purchase.
                    double rate=test_rate;
                    if(mark.advance>=14.605-7.85 && !touch.useful){
                        constexpr double entering=.10/(.045+.095);
                        rate=entering+(test_rate-entering)*smooth(touch.positive/24.);
                    }
                    fraction=room*std::min(1.,rate/std::max(.001,requested_rate));
                    drive_fraction=scale_time*room*std::min(1.,rate/test_rate);''')

def release(s):
    # Latch the previous loaded angle for regrasp only. Use the
    # current three pads' sustained participation for the spring.
    k='tripod::braced=mode==6 && flat && touch.useful && !touch.lost &&'
    return once(s,k,'tripod::braced=mode==6 && flat && touch.positive>=24 && !touch.lost &&')

def projected(s,constant_spring=False):
    """A nominal flank gives Y/X = tan(beta) for its normal direction.
    Set X to the measured common torque share divided by this slope.
    Only the preload and the existing spring reference change. Keep the
    same filtered pressure servo, motor stroke and independent alarms.
    """
    k='                    if(turn)nominal=19.6;'
    s=once(s,k,'''                    if(turn){
                        static const double h=.5*1.84*3.141592653589793/180.;
                        static const double beta=std::atan2(.355-24.*(1.-std::cos(h)),24.*std::sin(h));
                        static const double entry=27.6*std::cos(beta+std::atan(mu));
                        // Follow the load along the nominal normal. At
                        // light loads, allow a pad to find the next flank.
                        const double X=T/(.003*radius*std::tan(beta));
                        nominal=std::clamp(X,entry,19.6);
                    }''')
    # Compare the same compliant entry followed by the unchanged
    # passive drive. This changes only the target before shared load.
    if constant_spring:return s
    return once(s,'const double gap=(.16282*19.6-.07803*z)/stiff[k];',
                 'const double gap=(.16282*nominal-.07803*z)/stiff[k];')

def seal_state(driver):
    """Switch only after two adjacent, low-force tactile registrations
    show travel into compression. No additional sensor or state."""
    k='        tripod::fresh_proof=flat && support;'
    return once(driver,k,k+'''
        // Before first contact, follow the established grip. Re-engaging
        // an already compressed seal needs the force reserve for a loaded
        // flank. The previous and current depths are both tactile.
        const double measured=mark.origin-mark.last;
        constexpr double compression=14.605-7.85;
        tripod::recontact=mark.count>=2. && !mark.reject &&
            std::min(measured,measured-mark.increment)>=compression;''')

def confirmed(s):
    s=projected(s)
    k='inline thread_local bool fresh_proof=false;'
    s=once(s,k,k+'\ninline thread_local bool recontact=false;')
    return once(s,'nominal=std::clamp(X,entry,19.6);',
                'nominal=recontact?std::clamp(X,entry,19.6):19.6;')
