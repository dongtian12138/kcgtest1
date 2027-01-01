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
