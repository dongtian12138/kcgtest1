"""Cap pressure at the pre-test purchase estimate for a loaded grasp.
The independent motion, work test and all protection are left intact."""
from 指令 import once
def pulse(s,version):
    if version=='proof_helix':
        s=pulse(s,'proof_roll')
        # A pressure test is not another full-pitch insertion. A measured
        # excess over the wrist helix indicates flexure or pad slip.
        k='''                        const double v=std::clamp((f[2]-demand)*.26+
                            (sensor.q[2]-a.goal[2]),-2.,2.);'''
        return once(s,k,'''                        const double arc=std::max(0.,twist_start-sensor.q[5]);
                        const double plunge=held_start-sensor.q[2]-arc*7.62/(2.*M_PI);
                        const double spread=std::max(2.*trial.quant,mark.dispersal);
                        const double extra=std::max(0.,plunge-spread);
                        const double v=std::clamp((f[2]-demand)*.26+
                            (sensor.q[2]-a.goal[2])+extra/.10,-2.,2.);''')
    key='''                if(mode==5 && test.active && held_pressure>0. && age<=transfer_j::duration){
                    const double u=std::clamp(age/transfer_j::move_s,0.,1.);
                    const double share=16.*u*u*(1.-u)*(1.-u);
                    const double smooth=.55/(.003*tripod::radius*tripod::mu);
                    tripod::probe_pressure=held_pressure+share*(smooth-held_pressure);
                }'''
    if version=='proof_ceiling':
        replacement='''                // Keep the pressure inferred from the drive. Do not
                // restore the smooth-pad squeeze during a loaded proof.'''
    elif version=='proof_balance':
        replacement=once(key,'                    tripod::probe_pressure=held_pressure+share*(smooth-held_pressure);',
           '''                    // Pay for the measured arc. As long as the
                    // grip does the target work there is no reason to
                    // restore the smooth-pad pressure. Two encoder bins
                    // define the continuous ramp to the original envelope.
                    const double moved=std::max(0.,test.start-test.prev);
                    const double owed=tripod::reference_torque*moved*rad-test.work;
                    const double reserve=service()*.20*rad;
                    const double top_up=std::clamp(owed/reserve,0.,1.);
                    tripod::probe_pressure=held_pressure+top_up*share*(smooth-held_pressure);''')
    elif version=='proof_roll':
        replacement=once(key,'                    const double share=16.*u*u*(1.-u)*(1.-u);',
            '''                    // Let the wrist settle into motion before
                    // adding the smooth-pad load. Only restore the full
                    // original envelope after a measured half stroke.
                    const double moved=std::max(0.,test.start-test.prev);
                    const double share=16.*u*u*(1.-u)*(1.-u)*
                                std::min(1.,2.*moved/transfer_j::stroke);''')
    else:raise KeyError(version)
    return once(s,key,replacement)

def budget(s):
    # Reduce the velocity-scheduled grip on surplus work, only while the
    # existing independent probe is active. All powered movements, actual
    # encoder readback, time, work, observability and release tests remain.
    k='''                    const double smooth=.55/(.003*tripod::radius*tripod::mu);
                    tripod::probe_pressure=held_pressure+share*(smooth-held_pressure);'''
    return once(s,k,'''                    // Ignore apparent extra budget due to the last
                    // two encoder bins. Under a deficit keep the old
                    // envelope. Never ask for more than smooth-pad load.
                    const double progress=std::max(0.,test.start-test.prev);
                    const double target=service()*rad*(transfer_j::stroke+.20);
                    const double remaining=rad*std::max(.20,transfer_j::stroke-progress);
                    const double unit=.003*tripod::radius*tripod::mu;
                    const double demand=std::max(held_pressure,(target-test.work)/(remaining*unit));
                    const double smooth=std::min(.55/unit,demand);
                    tripod::probe_pressure=held_pressure+share*(smooth-held_pressure);''')
