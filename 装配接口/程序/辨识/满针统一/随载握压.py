"""Pilot-only control proposal. No change to the contact law, actuation,
saturation, event monitoring, high-load proof, or acceptance conditions."""
from 指令 import once

def free_grip(s):
    old='''                const double T=std::max(std::abs(e.twist),.55);'''
    new='''                const bool seeking=!flat_finish && !x.late && !x.proof;
                const double T=seeking?std::abs(e.twist):std::max(std::abs(e.twist),.55);'''
    s=once(s,old,new)
    old='''                double nominal=x.late?std::clamp(normal_plan,21.4,23.1):
                    std::min(normal_cap,std::max(1.12*normal_plan,19.6));'''
    new='''                // The R5 operating force is a reference, never a force
                // clamp. Project it onto a 3D contact cone, retaining
                // the existing reserve for motion and uneven sharing.
                const double unloaded=15./(1.12*std::hypot(1.,mu));
                double nominal=x.late?std::clamp(normal_plan,21.4,23.1):
                    std::min(normal_cap,std::max(1.12*normal_plan,seeking?unloaded:19.6));'''
    return once(s,old,new)
