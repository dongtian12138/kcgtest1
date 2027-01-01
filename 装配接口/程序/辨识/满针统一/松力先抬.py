"""Bound commanded pad opening by the observed withdrawal of the arm.
No additional travel, pressure, pose sensor or mechanical force signal.
"""
from 指令 import once

def synchronized(s):
    k='        tripod::V aperture{};'
    s=once(s,k,k+'\n        double clear_origin=0.;')
    code='''                    for(int k=0;k<3;++k){
                        if(transition.drain && step==transition.trigger)
                            aperture[k]=finger_packet[k]-3.*tripod::tick;
                        const double floor=std::min(previous_command[k],std::max(half[2+k],aperture[k]));'''
    return once(s,code,'''                    // Release the stored closure first. An open motion
                    // also moves a pad axially towards the flange. Grant
                    // only the clearance that has already been measured.
                    if(transition.drain && step==transition.trigger){
                        aperture=finger_packet;
                        clear_origin=sensor.q[2];
                    }
                    const double lift=std::max(0.,sensor.q[2]-clear_origin-trial.quant);
                    const double allow=std::min(3.*tripod::tick,lift/78.03);
                    for(int k=0;k<3;++k){
                        const double safe=aperture[k]-allow;
                        const double floor=std::min(previous_command[k],std::max(half[2+k],safe));''')

def early(s):
    """Begin the retreat at pressure handoff, with a short velocity ramp.
    The original stroke and maximum quintic velocity are retained. Both
    ends have zero speed and acceleration. Truncate to triangular speed
    for a very small offset. The rotation target is unchanged.
    """
    k='                        const double now=amount*smooth(tau*4./(amount*1.2));'
    return once(s,k,'''                        // Reserve outward motion early against compliance
                        // recovery. The pressure handoff still triggers this
                        // trajectory and measured lift controls the aperture.
                        constexpr double cap=1.875*4./1.2;
                        const double rise=std::min(.045,amount/cap);
                        const double duration=amount/cap+rise;
                        const auto ramp=[&](double t){
                            const double u=std::clamp(t/rise,0.,1.);
                            return cap*rise*u*u*u*(1.-.5*u);
                        };
                        const double now=tau<rise?ramp(tau):
                            (tau<=duration-rise?cap*(tau-.5*rise):
                             amount-ramp(duration-tau));''')

def recovery(s):
    """Measure the outward part of the trajectory after elastic rebound.
    Limit the adjustment to one tick. A one-tick difference between
    position packets still yields zero permission from the low point.
    """
    k='        double clear_origin=0.;'
    s=once(s,k,k+'\n        double lowest_arm=0.;')
    k='                        clear_origin=sensor.q[2];'
    s=once(s,k,'                        lowest_arm=clear_origin=sensor.q[2];')
    return once(s,'                    const double lift=std::max(0.,sensor.q[2]-clear_origin-trial.quant);',
      '''                    if(transition.drain)
                        lowest_arm=std::clamp(std::min(lowest_arm,sensor.q[2]),
                                              clear_origin-trial.quant,clear_origin);
                    const double lift=std::max(0.,sensor.q[2]-lowest_arm-trial.quant);''')
