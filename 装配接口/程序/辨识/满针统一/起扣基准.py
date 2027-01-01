"""Use the measured unloaded wrench and a common contact plane during
the loosely supported lead-in. No privileged load, scene or contact state."""
from 指令 import once

def align(s,mode):
    # Hold the current approach axis. XY compliance remains active.
    start=s.index('                if(hanging&&!bridge.bad){')
    end=s.index('            }\n            if(delivered){',start)
    assert '42.6' in s[start:end] and 'a.goal[3]=q[0]'in s[start:end]
    if mode not in ('feed_witness','plane_witness'):s=s[:start]+s[end:]
    k='            if(hanging && !reg.active && !bridge.bad){'
    a=s.index(k);b=s.index('            std::array<double,3> finger_packet{};',a)
    old=s[a:b];i=old.index('                // Resolve');j=old.index('                    edge_packets=')
    updated=old[:i]+'''                // A reaction through the grasp centre includes the moment
                // of the lateral force about the sensor reference. Resolve
                // both at the same plane and remove the measured empty load.
                if(delivered && inhibited<0.){
                    const auto& base=reg.model.rest;
                    constexpr double H=42.6;
                    const double F=f[2]-reference.ref_f;
                    const double mx=f[3]-base[3]+H*(f[1]-base[1]);
                    const double my=f[4]-base[4]-H*(f[0]-base[0]);
                    const double noise=3000.*std::hypot(reference.sm,reference.sm);
                    const double M=sensor.measured[5]-a.bias[5]-1000.*reference.ref_m;
                    constexpr double tan_a=7.62/(2.*3.141592653589793*20.);
                    constexpr double lever=20.*(.12+tan_a)/(1.-.12*tan_a);
                    const bool blocked=F>3.*reference.sf &&
                        std::hypot(mx,my)>tripod::radius*F+noise &&
                        M>lever*F+noise;
'''+old[j:]
    if mode=='feed_witness':updated=old
    if mode in ('lead_conflict','feed_witness','plane_witness'):
        # Outside the nominal axial footprint is evidence of bending,
        # not evidence of blocked rotation. Look for the missing feed
        # using encoder readings anchored after the pressure ramp.
        initial='                    const bool blocked='
        updated=once(updated,initial,'''                    if(age<=build_time){
                        origin_z=sensor.q[2];origin_roll=sensor.q[5];
                    }
                    const double feed=origin_z-sensor.q[2];
                    const double lead=(origin_roll-sensor.q[5])*(7.62/(2.*3.141592653589793));
                    const bool loss_of_feed=lead-feed>2.*r[14]+1.e-8;
                    const bool blocked=(f[2]-reference.ref_f>=r[13] || loss_of_feed) && ''')
        if mode!='feed_witness':
            updated=once(updated,'(f[2]-reference.ref_f>=r[13] || loss_of_feed)','(F>=r[13] || loss_of_feed)')
        s=once(s,'        int edge_packets=0;','''        int edge_packets=0;
        double origin_z=held_start,origin_roll=twist_start;''')
    return once(s,old,updated)

def supported_tilt(s):
    # Same uncertainty rule as Feed::correct. A wrist turn or a tactile
    # lip alone is not a certificate of rotation. The agreement only
    # decides whether to excite the angular DOFs in this early grasp.
    s=align(s,'feed_witness')
    k='        const bool hanging=capturing && free_reference && lead_observed;'
    s=once(s,k,k+'''
        const bool following=history.forward && mark.increment>r[14] &&
             history.lower()>r[14] &&
             std::abs(mark.advance-across::lead*history.path)<=
                     std::max(r[14],across::lead*history.path_sd());''')
    return once(s,'                if(hanging&&!bridge.bad){',
        '                if(hanging&&!following&&!bridge.bad){')
