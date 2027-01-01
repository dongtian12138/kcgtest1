"""Project the measured vector onto a nominal loaded V flank.

The two contact-side components compete for the same tangential cone.
This is an allocation prior; it is never a proof of slip or engagement.
The normal force law, motor limits, physical steps and veto are unaltered.
"""
from 指令 import once

def allocate(src):
    line='                            planar=tripod::sum(planar,tripod::scale(weight*room,tripod::t[h]));'
    # The arm's existing transverse-velocity projection already handles
    # net-zero tangent differences. Correct the weight of a loaded face
    # if a realizable local traction cannot cover the observed demand.
    return once(src,line,'''                            double share=weight*room;
                            if(touch.positive>=24 && touch.reliable() && turning_speed>0.){
                                // Nominal S5 flute. Same geometry used in the pressure law.
                                static const double half=.5*1.84*rad;
                                static const double flank=std::atan2(.355-24.*(1.-std::cos(half)),24.*std::sin(half));
                                static const double c=std::cos(flank),s=std::sin(flank);
                                const double compression=c*e.normal[h]+s*e.side[h];
                                const double shear=c*e.side[h]-s*e.normal[h];
                                const double sliding=tripod::mu*std::max(0.,compression);
                                const double capacity=std::sqrt(std::max(0.,sliding*sliding-e.axial[h]*e.axial[h]));
                                const double uncertainty=3.*reference.sm/(.003*tripod::radius);
                                const double deficit=std::max(0.,shear-capacity-uncertainty);
                                const double speed=rad*turning_speed*tripod::radius;
                                share-=std::min(1.,.26*deficit/speed);
                            }
                            planar=tripod::sum(planar,tripod::scale(share,tripod::t[h]));''')

def purchase(src):
    """Stop chasing load differences once both outer fingers can
    contribute the same service torque. Keep the very same palm travel
    and rate as well as the original unloading and risk overrides.
    """
    key='                    const double aim=range*tripod::bound((lateral1-lateral3)/baseline,1.);'
    return once(src,key,'''                    // Once the grip is established, treat shared support
                    // as a capacity. A falling radial estimate cannot
                    // raise a digit's credit above its service share.
                    const auto credit=[&](double y){
                        return touch.reliable()?std::min(baseline,y):y;
                    };
                    const double aim=range*tripod::bound((credit(lateral1)-credit(lateral3))/baseline,1.);''')
