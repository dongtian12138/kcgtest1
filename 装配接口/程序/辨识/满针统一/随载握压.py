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

def plan(s):
    from 受载换相 import return_control
    s=return_control(s,'support_effort')
    old='        tripod::fresh_proof=flat && support;'
    return once(s,old,old+'''
        // Estimate the upper end of the next drive using the two
        // existing observers and the full axial travel. The first
        // possible spring mouth is a geometric scale only. A loaded
        // regrasp, missing datum or reverse never earns lighter effort.
        tripod::preview_force=0.;
        if(engaged && !flat && !support && mark.count>0. && !mark.reject){
            for(int ix=j;ix<count;++ix){
                const double *move=ix==j?r:table+ix*COL;
                if(move[0]!=6.)continue;
                constexpr double margin=9.4615+1.87-7.85;
                const double upper=std::max(mark.advance,history.center(0.))
                    + 2.*article::half + move[2]*across::lead;
                if(move[2]>0. && upper+trial.quant<margin)
                    tripod::preview_force=move[13];
                break;
            }
        }''')

def light(s):
    s=free_grip(s)
    head='inline thread_local bool braced=false;'
    s=once(s,head,head+'\ninline thread_local double preview_force=0.;')
    s=once(s,'const bool seeking=!flat_finish && !x.late && !x.proof;',
       'const bool seeking=preview_force>0. && !flat_finish && !x.late && !x.proof;')
    a=s.index('                // The R5 operating force')
    b=s.index('                double nominal=',a)
    return s[:a]+'''                // While clear of the springs, size the common preload
                // for the planned axial reaction. Increase it with the
                // measured combined effort, retaining the 12% reserve.
                const double unloaded=1.12*preview_force/(3.*mu);
'''+s[b:]
