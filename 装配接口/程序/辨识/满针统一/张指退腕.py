"""Compare two ungraded, sensed partial-open wrist motions. No geometric
distance, simulated contact force, true seating depth or scene id input."""
from 指令 import once

def applying(s,mode):
    if 'const bool repeated_support='not in s:
        from 受载换相 import return_control
        s=return_control(s,'support_effort')
    k='                a.carried=load+ramp*(r[5]-load);'
    a='''                // A non-terminal upper-band grasp is being released.
                // Preserve the guarded opening and measurement order.
                if(flat && mark.chosen>26.6 && !clamp.challenge.active &&
                   j==shoulder+3 && !reg.active && !bridge.bad){
'''
    if mode=='catch_open':
        b='''                    // Remove measured axial sag beyond one encoder bin
                    // on the wrist response time. Stay below the ordinary
                    // 4 mm / 1.2 s retraction's peak command velocity.
                    constexpr double vmax=1.875*4./1.2;
                    const double sag=std::max(0.,held_start-sensor.q[2]-trial.quant);
                    const double limit=mark.chosen-26.6;
                    a.goal[2]=std::min(start[2]+limit,a.goal[2]+dt*std::min(vmax,sag/.045));
'''
    elif mode=='opening_arc':
        b='''                    // Arc height follows the same three Hall increments
                    // and flexion lever used in the preceding release. Both
                    // velocity and offset vanish at the ends of the stroke.
                    constexpr double amount=3.*tripod::tick*78.03;
                    a.goal[2]=start[2]+amount*4.*ramp*(1.-ramp);
'''
    else:raise ValueError(mode)
    return once(s,k,k+'\n'+a+b+'                }')

def share_lift(s,kind):
    # Start part of the existing transfer lift with the partial opening.
    # Use no extra excursion. The second movement consumes the difference.
    if 'const bool repeated_support='not in s:
        from 受载换相 import return_control
        s=return_control(s,'support_effort')
    s=once(s,'    int shoulder=-1;','''    int shoulder=-1;
    double advance_lift=0.;''')
    k='                a.carried=load+ramp*(r[5]-load);'
    pref='''                // Share the 4 mm withdrawal between partial opening and
                // the usual clearance motion. Never lift through an alarm,
                // final proof or an unreliable bridge signal.
                if(flat && mark.chosen>26.6 && !clamp.challenge.active &&
                   j==shoulder+3 && !reg.active && !bridge.bad){
                    const double credit=mark.chosen-26.6;
                    advance_lift=credit*ramp;
                    a.goal[2]=start[2]+advance_lift;
                }'''
    if kind=='load_lift':
        pref=once(pref,'j==shoulder+3 && !reg.active', 'j==shoulder+3 && free_reference && !reg.active')
    s=once(s,k,k+'\n'+pref)
    k='                if(spread)a.goal[2]=start[2]-ramp*tripod::hover;'
    s=once(s,k,'''                if(open_test && advance_lift>0.)
                    a.goal[2]-=ramp*std::min(advance_lift,r[4]);
'''+k)
    return once(s,'        if(open_test && reg.active){','''        if(open_test)advance_lift=0.;
        if(open_test && reg.active){''')

def sweep(s,kind):
    # The axial rim measurement in free support can float over the full
    # bearing end play. Detect the load redistribution on approach as well
    # as on the repeated grasp. No terminal decision uses this interval.
    s=share_lift(s,'load_lift')
    if kind=='span_lift':
        name='mark.advance>=compression || repeated_support'
        assert s.count(name)==2
        return s.replace(name,'''mark.advance>=compression || repeated_support ||
                       (free_reference && mark.advance+2.*article::half>=compression)''')
    raise KeyError(kind)

def excess_slide(s,kind):
    """On first loading bound axial plunge in excess of wrist helical motion.
    No absolute hand pose, scene, part state or geometric query is consulted.
    A Hall probe's measured spread supplies a natural tolerance. The wrist
    can slip at any time, so the helix is only an upper travel reference.
    """
    s=share_lift(s,'share_lift')
    s=once(s,'    double advance_lift=0.;','''    double advance_lift=0.;
    bool axial_relief=false;''')
    s=once(s,'        if(mode==6){grasp_pose=a.goal;', '''        if(mode==6)axial_relief=false;
        if(mode==6){grasp_pose=a.goal;''')
    s=once(s,'j==shoulder+3 && !reg.active && !bridge.bad){\n                    const double credit',
          'j==shoulder+3 && axial_relief && !reg.active && !bridge.bad){\n                    const double credit')
    k='''                a.goal[2]-=dt*v;
                sample_height=r[16]>0.;'''
    correction='''                // Pressure following can advance the wrist faster than the
                // nut. Use the *measured* wrist arc as a generous allowance
                // even with slip. Never infer thread depth or seating here.
                if(flat && support && !repeated_support && mark.samples>=60. &&
                   !mark.reject && !reg.active && !bridge.bad){
                    const double arc=std::max(0.,twist_start-sensor.q[5]);
                    const double plunge=held_start-sensor.q[2]-arc*7.62/(2.*M_PI);
                    const double spread=std::max(2.*trial.quant,mark.dispersal);
                    if(plunge>spread){
                        // Decompress the excess over one wrist observation
                        // window. Keep the existing speed and alarm limits.
                        v=std::clamp(v-(plunge-spread)/.10,-r[5],r[5]);
                        axial_relief=true;
                    }
                }
'''
    if kind!='lead_guard':raise ValueError(kind)
    return once(s,k,correction+k)

def tactile_span(s):
    """Share load and begin withdrawal earlier when a change in consecutive
    rim heights is unresolved within the measured band and the full axial
    play reaches the seal. No reference to gravity, absolute pose or IDs."""
    s=share_lift(s,'share_lift')
    k='        constexpr double compression=14.605-7.85;'
    s=once(s,k,k+'''
        // A small change of the last two shoulder readings is ambiguous
        // if the whole end play could already span initial seal contact.
        // This is caution during motion only. It gives no permission to
        // release and carries no evidence of actual thread displacement.
        const bool unresolved_rim=mark.bearing && mark.count>=2. &&
            mark.samples>=60. && !mark.reject && mark.advance<compression &&
            mark.advance+2.*article::half>=compression &&
            std::abs(mark.increment)<=std::max(mark.dispersal,2.*trial.quant);''')
    k='mark.advance>=compression || repeated_support'
    assert s.count(k)==2
    s=s.replace(k,k+' || unresolved_rim')
    return once(s,'j==shoulder+3 && !reg.active && !bridge.bad){\n                    const double credit',
          'j==shoulder+3 && unresolved_rim && !reg.active && !bridge.bad){\n                    const double credit')
