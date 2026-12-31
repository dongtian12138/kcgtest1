"""Use measured wrench to avoid forcing a skewed entrance. This control
code receives no contact truth, guide labels, trial identity or environment."""
from 指令 import once
def admission(s,method):
    # Span of a single measured axial end-play. Only pre-mesh pressure
    # control is changed; all terminal testing remains independent.
    k='        double brake_start=-1.;'
    s=once(s,k,k+'''
        const bool capturing=mode==6 && r[2]>0. && !mark.bearing && !support &&
              mark.advance<2.*article::half;
        int edge_packets=0;
        double inhibited=-1.;''')
    k='            const bool delivered=(step%(8*subdiv)==0);'
    s=once(s,k,k+'''
            double eccentric=0.;
            if(capturing && !reg.active && !bridge.bad){
                // Resolve a bending moment against the current wrist
                // reaction, not against commanded depth or visual pose.
                const double R=tripod::radius;
                const double bend=std::hypot(f[3],f[4]);
                const double noise=3000.*std::hypot(reference.sm,reference.sm);
                const double outside=bend-R*std::max(0.,f[2])-noise;
                eccentric=std::clamp(outside/(R*r[3]),0.,1.);
                if(delivered && inhibited<0.){
                    const double M=sensor.measured[5]-a.bias[5];
                    constexpr double tan_a=7.62/(2.*3.141592653589793*20.);
                    constexpr double lever=20.*(.12+tan_a)/(1.-.12*tan_a);
                    const bool blocked=outside>0.&&f[2]>3.*reference.sf &&
                        M>lever*std::max(0.,f[2])+noise;
                    edge_packets=blocked?edge_packets+1:0;
                    if(edge_packets>=6)inhibited=age;
                }
            }''')
    k='                turning_speed=speed;'
    s=once(s,k,'''                if(inhibited>=0.){
                    ramp=rotation/r[2];
                    speed=0.;drive_fraction=0.;
                }
'''+k)
    k='                a.goal[2]-=dt*v;\n                sample_height=r[16]>0.;'
    s=once(s,k,'''                if(inhibited>=0.){
                    // Bleed axial loading under the existing speed
                    // envelope. A fresh grip will retest the entrance.
                    const double light=std::max(r[19]*.25,3.*reference.sf);
                    v=std::clamp(.26*(light+reference.ref_f-f[2])+.65*(a.goal[2]-sensor.q[2]),-r[5],0.);
                }
'''+k)
    k='''                    a.goal[k]+=dt*std::clamp(1.8*dx+2.*track,-1.5,1.5);'''
    scale={'arrest':'0.','float_rim':'eccentric','side_rim':'(inhibited>=0.?1.:0.)','free_rim':'(capturing?1.:0.)'}[method]
    return once(s,k,'''                    const double blend='''+scale+''';
                    const double centre=1.8*dx+2.*track;
                    const double relaxed=reg.model.free_xy[k]-a.goal[k]+.45*(f[k]-reg.model.rest[k]);
                    a.goal[k]+=dt*std::clamp(centre+blend*(relaxed-centre),-1.5,1.5);''')

def balance_axis(s,kind):
    # Reconstruct tilt moment about the middle of the nominal guided
    # length. Only the unloaded force reference, the wrist and the
    # measured position of the tool in its entry frame are used.
    s=admission(s,'arrest')
    k='        int edge_packets=0;'
    s=once(s,k,'''        const bool lightly_supported=reference.ref_f<3.*reference.sf;
        const bool guiding=capturing && lightly_supported;
'''+k)
    s=once(s,'            if(capturing && !reg.active && !bridge.bad){','            if(guiding && !reg.active && !bridge.bad){')
    k='''                    const double blend=0.;
                    const double centre=1.8*dx+2.*track;
                    const double relaxed=reg.model.free_xy[k]-a.goal[k]+.45*(f[k]-reg.model.rest[k]);
                    a.goal[k]+=dt*std::clamp(centre+blend*(relaxed-centre),-1.5,1.5);'''
    # Separate translation in the guide plane from tool motion induced
    # by the change of angle. Enter when passive support is unresolved.
    s=once(s,k,'''                    const double centre=1.8*dx+2.*track;
                    a.goal[k]+=dt*std::clamp(centre,-1.5,1.5);''')
    k='''                    a.goal[k]+=dt*std::clamp(centre,-1.5,1.5);'''
    factor={'pivot':'1.','tilt':'0.','mid_floating':'1.'}[kind]
    s=once(s,k,k+'''
                }
                if(guiding && !bridge.bad){
                    const double h=6.-7.85*.5-sensor.q[2];
                    const double torque_error=3.*std::hypot(1000.*reference.sm,h*reference.sf);
                    const double range=2.*(17.9705-17.837147)/7.85;
                    tripod::V M={f[3]+h*f[1],f[4]-h*f[0],0.};
                    const double size=tripod::norm(M);
                    const double correction=.26*std::max(0.,size-torque_error)/
                                           (tripod::radius*tripod::radius);
                    const double rate=std::min(correction,4.*rad)/std::max(1.e-9,size);
                    tripod::V q={a.goal[3]+dt*rate*M[0],a.goal[4]+dt*rate*M[1],0.};
                    q=tripod::scale(std::min(1.,range/std::max(1.e-9,tripod::norm(q))),q);
                    const double pivot='''+factor+'''*h;
                    a.goal[0]-=pivot*(q[1]-a.goal[4]);
                    a.goal[1]+=pivot*(q[0]-a.goal[3]);
                    a.goal[3]=q[0];a.goal[4]=q[1];''')
    if kind=='mid_floating':
        k='                    const double centre=1.8*dx+2.*track;'
        s=once(s,k,'''                    const double centre=guiding?reg.model.free_xy[k]-a.goal[k]+.26*(f[k]-reg.model.rest[k]):
                        1.8*dx+2.*track;''')
    k='                if(spread)a.goal[2]=start[2]-ramp*tripod::hover;'
    return once(s,k,'''                if(open_test && !reg.active && !bridge.bad && lightly_supported){
                    a.goal[3]=(1.-ramp)*start[3];a.goal[4]=(1.-ramp)*start[4];
                }
'''+k)

def set_axis(s,kind):
    # Let the held sleeve translate and tilt under a small load before
    # attempting a turn if there is no resolved passive support. The
    # existing low-thrust and transfer limits apply identically throughout.
    s=admission(s,'arrest')
    s=once(s,'        int edge_packets=0;','''        const bool hanging=capturing && reference.ref_f<3.*reference.sf;
        if(hanging){
            build_time=transfer_j::move_s;
            N+=std::lround(build_time/dt);
        }
        int edge_packets=0;''')
    s=once(s,'            if(capturing && !reg.active && !bridge.bad){','            if(hanging && !reg.active && !bridge.bad){')
    k='                if(inhibited>=0.){\n                    // Bleed axial loading'
    s=once(s,k,'''                if(hanging){
                    const double target=r[3]*smooth(age/1.5);
                    const double push=target+reference.ref_f-f[2];
                    v=std::clamp((7.62/360.)*speed+.26*push+.65*(a.goal[2]-sensor.q[2]),-r[5],r[5]);
                }
'''+k)
    k='''                    const double blend=0.;
                    const double centre=1.8*dx+2.*track;
                    const double relaxed=reg.model.free_xy[k]-a.goal[k]+.45*(f[k]-reg.model.rest[k]);
                    a.goal[k]+=dt*std::clamp(centre+blend*(relaxed-centre),-1.5,1.5);'''
    if kind=='axial_only':
        return once(s,k,'''                    a.goal[k]+=dt*std::clamp(1.8*dx+2.*track,-1.5,1.5);''')
    h={'guide_center':'6.-.5*7.85-sensor.q[2]','grip_center':'42.6','tip_center':'0.'}[kind]
    s=once(s,k,'''                    const double centre=1.8*dx+2.*track;
                    const double relax=reg.model.free_xy[k]-a.goal[k]+.26*(f[k]-reg.model.rest[k]);
                    a.goal[k]+=dt*std::clamp(hanging?relax:centre,-1.5,1.5);
                }
                if(hanging&&!bridge.bad){
                    const double h='''+h+''';
                    const double sigma=std::hypot(1000.*reference.sm,h*reference.sf);
                    tripod::V M={f[3]+h*f[1],f[4]-h*f[0],0.};
                    const double size=tripod::norm(M);
                    const double rate=.26*std::max(0.,size-3.*sigma)/(tripod::radius*tripod::radius);
                    const double angle=std::min(rate,4.*rad)*dt/std::max(1.e-9,size);
                    const double limit=2.*(17.9705-17.837147)/7.85;
                    tripod::V q={a.goal[3]+angle*M[0],a.goal[4]+angle*M[1],0.};
                    q=tripod::scale(std::min(1.,limit/std::max(1.e-9,tripod::norm(q))),q);
                    a.goal[0]-=h*(q[1]-a.goal[4]);
                    a.goal[1]+=h*(q[0]-a.goal[3]);
                    a.goal[3]=q[0];a.goal[4]=q[1];''')
    k='                if(spread)a.goal[2]=start[2]-ramp*tripod::hover;'
    return once(s,k,'''                if(open_test && !reg.active && !bridge.bad && reference.ref_f<3.*reference.sf){
                    a.goal[3]=(1.-ramp)*start[3];a.goal[4]=(1.-ramp)*start[4];
                }
'''+k)

def coast_recover(s,method):
    # Pause only commanded stroke progress under a sustained excess of
    # torsional and bending resistance. Keep real elapsed time and all
    # interlock timers running. Return the rate smoothly when the
    # filtered axial and torsional loads demonstrably recede.
    s=set_axis(s,'grip_center')
    k='        double inhibited=-1.;'
    s=once(s,k,k+'''
        int clean_packets=0;
        double funded=0.,restart=-1.,rate_scale=1.;''')
    k='                const double moving=std::max(0.,age-build_time);'
    s=once(s,k,'''                if(hanging && !reg.active && !bridge.bad){
                    if(inhibited>=0. && delivered && funded<transfer_j::move_s){
                        const double limit=3.*std::hypot(reference.sm,reference.sm);
                        const bool relieved=f[2]-reference.ref_f<.5*r[3] &&
                           std::abs(.001*f[5]-reference.ref_m)<limit && tripod::min3(bridge.smooth)>bridge.band();
                        clean_packets=relieved?clean_packets+1:0;
                        if(clean_packets>=24){
                            restart=age;inhibited=-1.;edge_packets=clean_packets=0;
                        }
                    }
                    rate_scale=inhibited>=0.?0.:(restart>=0.?smooth((age-restart)/(4.*.045)):1.);
                    const double deferred=std::min(dt*(1.-rate_scale),std::max(0.,transfer_j::move_s-funded));
                    if(deferred>0.){
                        const int old_ticks=std::lround(funded/dt);
                        funded+=deferred;N+=std::lround(funded/dt)-old_ticks;
                    }
                }
                const double moving=std::max(0.,age-build_time-funded);''')
    k='                double speed=requested_rate*scale_time*fraction;'
    s=once(s,k,'                double speed=requested_rate*scale_time*fraction*rate_scale;')
    if method=='smooth_entry':
        # Trial speed of 11 degrees per second for light-load alignment.
        k='            build_time=transfer_j::move_s;'
        s=once(s,k,'''            const double crest_rate=1.98/(4.*.045);
            std::copy_n(r,COL,paced.begin());
            paced[1]=std::max(r[1],1.875*r[2]/crest_rate);
            r=paced.data();N=std::lround(r[1]/dt);
'''+k)
    return s

def capture_once(s):
    """One load-guided stroke. No separate pause/restart clock.
    An eccentric overload can cut that stroke short but cannot grant
    seating, a release or any progress credit. The next grasp remeasures.
    """
    from 连续减载 import power_hold
    if 'held_pressure+share*share*'not in s:s=power_hold(s)
    s=set_axis(s,'grip_center')
    a='        const bool hanging=capturing && reference.ref_f<3.*reference.sf;'
    s=once(s,a,'''        const bool free_reference=reference.opened && std::abs(reference.ref_f)<3.*reference.sf;
        const bool hanging=capturing && free_reference;''')
    k='            build_time=transfer_j::move_s;'
    # 11 degrees/s is a controller working point, not a hardware limit.
    # Use exactly the same motion that was screened on the second stroke.
    s=once(s,k,'''            constexpr double crest_rate=11.;
            std::copy_n(r,COL,paced.begin());
            paced[1]=std::max(r[1],1.875*r[2]/crest_rate);
            r=paced.data();N=std::lround(r[1]/dt);
'''+k)
    # A high bending moment without a normal support footprint is only
    # a veto. It does not identify any named physical state.
    s=once(s,'            double eccentric=0.;','')
    s=once(s,'                eccentric=std::clamp(outside/(R*r[3]),0.,1.);','')
    s=once(s,'''                    if(edge_packets>=6)inhibited=age;''','''                    if(edge_packets>=6){
                        inhibited=age;
                        N=std::min(N,i+1+int(std::lround(4.*.045/dt)));
                    }''')
    s=once(s,' && requested_rate>r[20]))jam+=',' && (hanging?speed:requested_rate)>r[20]))jam+=')
    s=once(s,'if(open_test && !reg.active && !bridge.bad && reference.ref_f<3.*reference.sf){',
      'if(open_test && !reg.active && !bridge.bad && free_reference && !mark.bearing && mark.advance<2.*article::half){')
    k='            if(mode==6&&reg.anchored&&!support&&!reg.active){'
    s=once(s,k,k+'''
                const double origin[]={a.goal[0],a.goal[1]};''')
    k='''                    a.goal[0]-=h*(q[1]-a.goal[4]);
                    a.goal[1]+=h*(q[0]-a.goal[3]);'''
    s=once(s,k,'''                    // Preserve a single common lateral command budget
                    // for the pivot AND the compliant translation.
                    const double delta[] = {h*(a.goal[4]-q[1]),h*(q[0]-a.goal[3])};
                    for(int n=0;n<2;n++){
                        const double next=a.goal[n]+delta[n];
                        a.goal[n]=std::clamp(next,origin[n]-1.5*dt,origin[n]+1.5*dt);
                    }''')
    return s

def acquired(s):
    # During the free search no rim-to-rim displacement is yet known.
    # Start supported motion only when the second measurement resolves
    # progress beyond the same deadband used by the motion estimator.
    if 'const bool free_reference='not in s:s=capture_once(s)
    k='        const bool hanging=capturing && free_reference;'
    s=once(s,k,'''        const bool lead_observed=mark.count>=2. && mark.advance>r[14];
        const bool hanging=capturing && free_reference && lead_observed;''')
    return once(s,' && free_reference && !mark.bearing && mark.advance<2.*article::half){',
        ' && free_reference && mark.count>=2. && !mark.bearing && mark.advance<2.*article::half){')
