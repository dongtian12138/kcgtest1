"""Use a measured off-axis reaction to stop an unconfirmed forward
stroke. No claim of engagement. Reuse the original axial relief and
subsequent open-hand retry. No true tilt, angle or shoulder force."""
from 指令 import once
def early(s):
    s=once(s,'            if(hanging && !reg.active && !bridge.bad){',
      '            if(capturing && (hanging || !lead_observed) && !reg.active && !bridge.bad){')
    return once(s,'''                    const bool blocked=(f[2]-reference.ref_f>=r[13] || loss_of_feed) && outside>0.&&f[2]>3.*reference.sf &&
                        M>lever*std::max(0.,f[2])+noise;''','''                    // During the initial, unconfirmed turn, bending plus
                    // sustained high torsion is cause for release even
                    // before there is an axial feed measurement.
                    const double F=std::max(0.,f[2]-reference.ref_f);
                    const bool blocked=hanging?
                        (F>=r[13] || loss_of_feed) && outside>0.&&f[2]>3.*reference.sf &&
                        M>lever*std::max(0.,f[2])+noise:
                        outside>0. && F>3.*reference.sf &&
                        M-1000.*reference.ref_m>R*std::max(r[3],F)+noise;''')
