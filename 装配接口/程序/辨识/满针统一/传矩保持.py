"""Bound a confirmation scan with physical angular travel instead of
confusing one 100 ms force valley with permanent loss of the surface.
The original lost flag remains latched for the release proof.
"""
from 指令 import once
from 换握保持 import committed
def pitch(s):
    if "const bool settling=mark.phase==2.;"not in s:s=committed(s)
    k='        double measured_start=-1.;'
    s=once(s,k,k+'''
        double last_contact_command=-1.;''')
    k='                if(support && flat && (touch.lost||finish))reserve=true;'
    return once(s,k,'''                if(support && flat && touch.lost){
                    // No proof can be armed once a grip has lost its
                    // purchase. A bounded search can avoid regrasping
                    // while one pad is merely between successive ribs.
                    if(last_contact_command<0.)last_contact_command=rotation;
                    const double left=1.98-(rotation-last_contact_command);
                    if(left<=transport*(.5*brake_time+2.*dt) ||
                       reg.active || bridge.bad || tripod::min3(bridge.smooth)<=bridge.band())
                        reserve=true;
                }
                if(support && flat && finish)reserve=true;''')

def resolved(s):
    # Require both a persistent shortfall and spatial evidence that it
    # has lasted through at least one possible recontact opportunity.
    # Each *new* shared contact must still meet the full 24-packet test.
    # A low-force valley ending at the travel limit cannot arm the proof.
    s=committed(s)
    k='            if(falling>=24 && !met)lost=true;'
    s=once(s,k,'''            constexpr double spacing=1.98*3.141592653589793/180.;
            if(falling>=24 && !met && std::abs(roll-wrist)>=spacing)lost=true;''')
    k='            release.armed=!touch.lost&&!redistributed'
    return once(s,k,'''            if(touch.falling>=24)touch.lost=true;
'''+k)

def rolling(s):
    # A valley irreversibly invalidates this grasp for final verification.
    # The wrist can still acquire the adjacent flank using ordinary low
    # grip feedback. Only a fresh full proof may release the assembly.
    s=pitch(s)
    k='                    if(last_contact_command<0.)last_contact_command=rotation;'
    return once(s,k,'''                    if(last_contact_command<0. || touch.positive>=24)
                        last_contact_command=rotation;''')

def landing(s):
    # Use the first newly confirmed grip to *finish* the stroke while it
    # is still supported, rather than to accelerate through another valley.
    # The original release veto is retained until a full fresh grip.
    s=pitch(s)
    k='                    if(last_contact_command<0.)last_contact_command=rotation;'
    return once(s,k,k+'''
                    if(touch.positive>=24){
                        touch.wrist=sensor.q[5];
                        reserve=true;
                    }''')

def power_scan(s):
    """One stroke, two independent constraints. Re-acquisition after
    a torque valley is limited by the power of the low-pressure service
    test and the next flute. Never restore this grip's release vote.
    """
    s=rolling(s)
    k='                    fraction=room*std::min(1.,test_rate/std::max(.001,requested_rate));\n                    drive_fraction=scale_time*room;'
    return once(s,k,'''                    // Once unseated from a working flank, use no more
                    // than service torque times service rate. Sensor
                    // torque limits the request, never grants progress.
                    const double resisting=std::max(service(),packet.moment-reference.ref_m);
                    const double power=touch.lost?service()/resisting:1.;
                    fraction=room*std::min(1.,test_rate*power/std::max(.001,requested_rate));
                    drive_fraction=scale_time*room*power;''')

def paired_power(s):
    """The grip is still ineligible for proof after a loss. Estimate the
    remaining drive if the largest *excess* tangential load is discarded.
    This is a search criterion, not a claim of guaranteed traction."""
    s=power_scan(s)
    k='            positive=share && observed>service?positive+1:0;'
    return once(s,k,'''            if(lost){
                const auto extra=tripod::sub(e.side,tripod::scale(tripod::mu,e.normal));
                const double others=3.*tripod::avg(extra)-tripod::max3(extra);
                share=tripod::min3(e.side)>noise && others>2.*noise;
            }
'''+k)

def bounded(s):
    # A loss deauthorizes the grip. A normal loaded advance may use the
    # measured extended sector, but a search should not buy extra wrist
    # travel once the nominal positive stroke has already been spent.
    s=power_scan(s)
    key='''                    if(last_contact_command<0. || touch.positive>=24)
                        last_contact_command=rotation;
                    const double left=1.98-(rotation-last_contact_command);'''
    s=once(s,key,'''                    const double available=table[j*COL+2]-rotation;
                    if(available>transport*(.5*brake_time+2.*dt) &&
                       (last_contact_command<0. || touch.positive>=24))
                        last_contact_command=rotation;
                    const double left=std::min(available,1.98-(rotation-last_contact_command));''')
    return once(s,'const double power=touch.lost?service()/resisting:1.;',
                  'const double power=last_contact_command>=0.?service()/resisting:1.;')
