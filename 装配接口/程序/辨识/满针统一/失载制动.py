"""Coordinated loss of axial and tangential support. Preserve the full
braking observation time, actuator bounds, alarm policy and proof stroke."""
from 指令 import once
def release(s):
    s=once(s,'        bool reacquiring=false;', '''        bool reacquiring=false;
        bool lost_load=false;''')
    key='                if(support && flat && (touch.lost||finish))reserve=true;'
    s=once(s,key,'''                // A single redistribution or a falling torque alone
                // is insufficient. Only when the existing purchase check
                // has failed AND both wrench components have dropped
                // relative to the last measured 100 ms, stop increasing
                // the target roll. The hand and arm still settle physically.
                if(delivered && support && flat && touch.lost && brake_start<0. &&
                   !reg.active && !bridge.bad && clamp.high.n>=24){
                    const double drop_f=clamp.high.axial-(packet.force-reference.ref_f);
                    const double drop_m=clamp.high.torque-(packet.moment-reference.ref_m);
                    lost_load=drop_f>3.*std::hypot(reference.sf,reference.sf) &&
                              drop_m>3.*std::hypot(reference.sm,reference.sm);
                }
'''+key)
    return once(s,'const double recovery=!reacquiring?1.:','const double recovery=lost_load?0.:!reacquiring?1.:')

def guarded_withdrawal(s):
    # The existing 3 s timeout of Transfer::add starts the release but
    # proves no load handoff. Demand at least the usual clearance control
    # for a guarded withdrawal, regardless of the earlier torque estimate.
    s=once(s,'const double now=held_pressure<=0.?amount*smooth(tau*4./(amount*1.2)):',
          '''const double now=held_pressure<=0. && transition.witness?
                            amount*smooth(tau*4./(amount*1.2)):''')
    return once(s,'''                    const double allow=held_pressure>0.?
                        std::min(3.*tripod::tick,lift/78.03):3.*tripod::tick;''',
          '''                    // A timeout permits withdrawal, not a blind
                    // opening. The normal overload retreat still overrides.
                    const bool follow=held_pressure>0. ||
                        (transition.drain && !transition.witness);
                    const double allow=follow?
                        std::min(3.*tripod::tick,lift/78.03):3.*tripod::tick;''')

def hold_plane(s):
    """During an unconfirmed probe avoid moving below the starting hand
    plane by more than measured rotation can explain. Hold direction is
    determined by a measured encoder, not an absolute pose estimate."""
    s=guarded_withdrawal(s)
    k='''            double drive_fraction=1.;'''
    s=once(s,k,'''            const double before_z=a.goal[2];
'''+k)
    k='''            if((uncouple||parting) && !test.active && !reg.active &&'''
    return once(s,k,'''            // A test below the drive reference is not a request
            // to keep inserting. Use a one-sided axial velocity floor
            // until ordinary controlled opening or active protection.
            if(mode==5 && test.active && flat && held_pressure<=0. &&
               !transition.drain && !reg.active && !bridge.bad){
                const double arc=std::max(0.,twist_start-sensor.q[5]);
                const double free_z=trial.quant+7.62*arc/(2.*M_PI);
                const double lost_z=held_start-sensor.q[2]-free_z;
                if(lost_z>1.e-9){
                    const double rate=std::min(2.,lost_z/.10);
                    a.goal[2]=std::min(start[2]+r[5],std::max(a.goal[2],before_z+rate*dt));
                }
            }
'''+k)
