"""Control-only screw effort allocation using sensed wrist torque.

For effective radius R, equal load sharing and frozen contact normals,
the axial plus circumferential part of squared effort is proportional to
  P**2 + (T(P)/R)**2.
With dT/dP=-k at constant total insertion load, stationarity gives
  P=k*T(P)/R**2.
The shoulder friction and seal forces are NOT added to k. No actual
depth, clamp force, friction measurement, or hidden connector state is
available. The estimate can only affect forward-drive axial velocity.
"""
from 指令 import once
def allocate(s,mode):
    k='''                    const double target=thrust*smooth(age/1.5);
                    v=std::clamp((7.62/360.)*speed+.26*(target+reference.ref_f-f[2])'''
    return once(s,k,'''                    // Minimise the nominal combined shear and axial
                    // effort. k and R in mm, measured moment in N mm.
                    constexpr double lead=7.62/(2.*3.141592653589793*20.);
                    constexpr double k=20.*(.12+lead)/(1.-.12*lead);
                    const double demand=k*(f[5]-1000.*reference.ref_m)/
                                        (tripod::radius*tripod::radius);
                    const double share=flat?std::clamp(demand,thrust,24.):thrust;
                    const double target=share*smooth(age/1.5);
                    v=std::clamp((7.62/360.)*speed+.26*(target+reference.ref_f-f[2])''')

def anticipatory(s):
    # Use the same objective *before* building force. A short impact may
    # already be over by the time the filtered wrist torque rises. The
    # design torque belongs to the connector fixture, not the scenario.
    k='    constexpr double fixture_reference='
    end=s.index('\n',s.index(k))
    s=s[:end]+'''
    constexpr double tangent=7.62/(2.*3.141592653589793*20.);
    constexpr double lead_arm=20.*(.12+tangent)/(1.-.12*tangent);
    constexpr double balanced_push=1000.*fixture_reference*lead_arm/
                           (tripod::radius*tripod::radius+lead_arm*lead_arm);'''+s[end:]
    return once(s,'const double thrust=mode==6?(support?(flat?5.:24.):r[3]):0.;',
              'const double thrust=mode==6?(support?(flat?std::clamp(balanced_push,r[3],24.):24.):r[3]):0.;')
