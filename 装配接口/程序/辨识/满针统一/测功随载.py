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

def level_first(s):
    """Avoid simultaneous power-based radial unloading and wrist leveling.
    Use exactly the same observability check as the measured tilt correction.
    No new threshold, pressure, proof trajectory or calibration."""
    align='''mode==5 && flat && held_pressure>0. && test.active && !reg.active &&
                   !bridge.bad && channel.valid && mark.samples>=60. && !mark.reject &&
                   mark.minB<=.5*flexion::quant'''
    # These two reads are separated by reg.update(). Do not move either.
    assert s.count(align)==1
    key='                    const double smooth=std::min(.55/unit,demand);'
    return once(s,key,'''                    // With a simultaneous correcting rotation, axial
                    // work alone no longer represents wrist work.
                    // Retain the original envelope while leveling.
                    const bool correcting='''+align+''';
                    const double smooth=correcting?.55/unit:std::min(.55/unit,demand);''')
