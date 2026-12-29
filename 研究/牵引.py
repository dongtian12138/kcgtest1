"""Test a common squeeze derived from holding capacity, without estimating slip from current."""
def limit(key,c,g,replace):
    if key in ('恒径','滚转','底矩','转矩先停','恒压底矩'):
        # Keep existing hold reference, include 3 sigma torque, bridge deadband
        # and the expected change in bridge output from the loaded chamfer.
        # Refuse to chase torque peaks with still more radial compression.
        a=g.index('                const double T=std::max(std::abs(e.twist),.55);')
        b=g.index('                // After braking use only',a)
        s='''                const double normal_cap=(limit-2.6)/std::hypot(1.,mu);
                const double hold=(.55+3.*.005)/(3.*mu*radius*.001);
                const double common_grip=hold+(.10+.0092*F/3.)/.120;
                double nominal=common_grip;
'''
        if key in ('恒径','滚转','转矩先停'):
            s+='''                if(!x.late){
                    const double torque=std::max(std::abs(e.twist),.55);
                    const double required=std::hypot(1000.*torque/radius,F)/(3.*mu);
                    nominal=std::min(normal_cap,std::max(1.12*required,19.6));
                }
'''
        if key=='滚转':
            s+='''                else nominal=std::max(common_grip,.715*std::cos(.29)/(3.*mu*radius*.001));
'''
        if key=='恒压底矩':
            s+='''                if(!x.late)nominal=std::hypot(hold,F/(3.*mu))+.10/.118;
'''
        g=g[:a]+s+g[b:]
    if key in ('转矩先停','柔制动'):
        # Brake at the holding design point plus the nominal three-sigma
        # wrist moment uncertainty. Keep the original release vote.
        c=replace(c,'f[5]-1000.*reference.ref_m>715.', 'f[5]-1000.*reference.ref_m>1000.*(.55+3.*reference.sm)')
    return c,g
