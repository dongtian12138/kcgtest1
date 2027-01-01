"""Cap pressure at the pre-test purchase estimate for a loaded grasp.
The independent motion, work test and all protection are left intact."""
from 指令 import once
def pulse(s,version):
    key='''                if(mode==5 && test.active && held_pressure>0. && age<=transfer_j::duration){
                    const double u=std::clamp(age/transfer_j::move_s,0.,1.);
                    const double share=16.*u*u*(1.-u)*(1.-u);
                    const double smooth=.55/(.003*tripod::radius*tripod::mu);
                    tripod::probe_pressure=held_pressure+share*(smooth-held_pressure);
                }'''
    if version=='proof_ceiling':
        replacement='''                // Keep the pressure inferred from the drive. Do not
                // restore the smooth-pad squeeze during a loaded proof.'''
    else:raise KeyError(version)
    return once(s,key,replacement)
