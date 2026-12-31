"""Closed-loop drive velocity in the three tangential coordinates.
The wrist and opposed swivels are already actuated. Force reconstruction
and hard trip logic are unchanged. No actual contact normal is an input."""
from 指令 import once
def distribute(s):
    from 整段旋进 import keep_traction
    return balance(keep_traction(s))

def balance(s):
    s=once(s,'            double drive_fraction=1.;','''            double drive_fraction=1.;
            double turning_speed=0.;''')
    k='                a.goal[5]=start[5]-rad*r[2]*ramp;'
    s=once(s,k,'                turning_speed=speed;\n'+k)
    k='''                    const double speed=actual-a.goal[k]+2.*track+.45*shear;'''
    s=once(s,k,'''                    double speed=actual-a.goal[k]+2.*track+.45*shear;
                    if(flat && support && touch.useful && !touch.lost && !bridge.bad){
                        // The observed excess over smooth Coulomb resistance
                        // is evidence of mechanical purchase only. Favour it
                        // for drive unless the same digit is already loaded.
                        const auto& e=reg.model;
                        tripod::V planar{};
                        for(int h=0;h<3;++h){
                            const double cone=tripod::mu*std::max(1.,e.normal[h]);
                            const double weight=std::clamp((e.side[h]-cone)/cone,0.,1.);
                            const double room=std::clamp((tripod::limit-e.risk[h])/
                                                        (tripod::limit-21.4),0.,1.);
                            planar=tripod::sum(planar,tripod::scale(weight*room,tripod::t[h]));
                        }
                        // The three tangents sum to zero. The minimum norm
                        // planar component affects only the load differences.
                        const auto inertial=tripod::apply(tripod::rot(sensor.q),
                             tripod::apply(tripod::rot(channel.offset),planar,true));
                        const double lift=-(2./3.)*rad*turning_speed*tripod::radius*inertial[k];
                        // Keep the unloaded reference. Clip the drift term
                        // to a single calibrated rib opening on either side.
                        const double rim=tripod::radius*rad*1.84;
                        speed=actual-a.goal[k]+lift+2.*(track-tripod::bound(track,rim));
                    }''')
    return s

def tangent(s):
    # Solve for the two lateral velocity differences from the three
    # tangential headrooms, preserving the common angular command.
    # Wrist speed is already multiplied by min(room): no pad can receive
    # more than nominal free speed from this term, or be driven backwards.
    from 整段旋进 import keep_traction
    s=balance(keep_traction(s))
    i=s.index('                        // The observed excess over smooth Coulomb resistance')
    j=s.index('                        // The three tangents sum to zero.',i)
    return s[:i]+'''                        const auto& e=reg.model;
                        tripod::V room{},planar{};
                        for(int h=0;h<3;++h)
                            room[h]=std::clamp((tripod::limit-e.risk[h])/(tripod::limit-26.2),0.,1.);
                        const double mean=tripod::avg(room);
                        if(mean>0.)for(int h=0;h<3;++h)
                            planar=tripod::sum(planar,tripod::scale(room[h]/mean-1.,tripod::t[h]));
'''+s[j:]

def minimax(s):
    # With three symmetric levers the minimax tangential load is T/(3R).
    # Apply only the two independent differences by wrist translation.
    # Bound the differential component by the forward wrist speed.
    from 整段旋进 import keep_traction
    s=balance(keep_traction(s))
    i=s.index('                        // The observed excess over smooth Coulomb resistance')
    j=s.index('                        // Keep the unloaded reference.',i)
    return s[:i]+'''                        const auto& e=reg.model;
                        double mean=tripod::avg(e.side);
                        tripod::V delta{};
                        for(int h=0;h<3;++h)
                            delta=tripod::sum(delta,tripod::scale((2./3.)*(e.side[h]-mean),tripod::t[h]));
                        const auto inertial=tripod::apply(tripod::rot(sensor.q),
                            tripod::apply(tripod::rot(channel.offset),delta,true));
                        const double velocity=rad*turning_speed*tripod::radius;
                        const double gain=std::min(.26,velocity/std::max(1.e-9,tripod::norm(inertial)));
                        const double lift=gain*inertial[k];
'''+s[j:]

def traction_centroid(s):
    # In the observed radial/tangential force plane, the signed force
    # distance to the limiting ray is d = y*cos(gamma)-x*sin(gamma).
    # For small planar translation u and equal local stiffness, that
    # distance decreases along cos(gamma)*t - sin(gamma)*n. This basis
    # still spans a symmetric tripod so the 2/3 inverse is exact.
    s=minimax(s)
    i=s.index('                        double mean=tripod::avg(e.side);')
    j=s.index('                        const auto inertial=',i)
    return s[:i]+'''                        static const double half_open=.5*1.84*rad;
                        static const double flank=std::atan2(.355-24.*(1.-std::cos(half_open)),24.*std::sin(half_open));
                        static const double c=std::cos(flank+std::atan(tripod::mu));
                        static const double b=std::sin(flank+std::atan(tripod::mu));
                        tripod::V delta{};
                        for(int h=0;h<3;++h){
                            const double error=e.side[h]*c-e.normal[h]*b;
                            const auto direction=tripod::sub(tripod::scale(c,tripod::t[h]),tripod::scale(b,tripod::n[h]));
                            delta=tripod::sum(delta,tripod::scale((2./3.)*error,direction));
                        }
'''+s[j:]
