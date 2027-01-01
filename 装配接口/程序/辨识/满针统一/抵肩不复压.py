"""Can the measured torque check be made without demanding additional
inward axial travel? Original wrench, transfer, arm, cable and motion
screens remain independent. No contact thresholds are moved.
"""
from 指令 import once
def neutral(s):
    k='                        a.goal[2]=std::clamp(a.goal[2]+dt*v,start[2]-1.,start[2]+r[5]);'
    return once(s,k,'''                        // Preserve current axial command or move outward
                        // once the forward stroke has demonstrated torque.
                        a.goal[2]=std::clamp(a.goal[2]+dt*v,start[2],start[2]+r[5]);''')

def higher(s):
    # Isolate a shallower rear-lip reference (one half of rated travel)
    # on the loaded grip. This bound is a geometric hypothesis only.
    assert s.count('27.8000')==4
    return s.replace('27.8000','27.2750')

def vote(s,method='float'):
    """Count actual accepted contact packets, not elapsed time. Each
    packet must have the closing sign at all three bridges. When a
    majority cannot establish the sign use less axial reach."""
    assert method in ('float','spread','median','radius')
    k='        tripod::V aperture{};'
    s=once(s,k,k+'\n        int three_positive=0;')
    k='                const bool settling=mark.phase==2.;'
    s=once(s,k,k+'\n                const double before=mark.samples;')
    k='                                            f[2]-reference.ref_f,delivered);'
    s=once(s,k,k+'''
                if(mark.samples>before && tripod::min3(bridge.smooth)>0.)++three_positive;''')
    if method in ('median','radius'):
        s=once(s,'tripod::min3(bridge.smooth)>0.)++three_positive;',
                 'tripod::min3(bridge.smooth)>.5*flexion::quant)++three_positive;')
    # Preserve the previous state marker when a pilot is resumed. These
    # are bounds of the high-grip region, not an inlet-specific whitelist.
    s=once(s,'(mark.chosen==26.6||mark.chosen==27.8000)','(mark.chosen>=26.6&&mark.chosen<=27.8)')
    s=once(s,'(mark.chosen!=26.6 && mark.chosen!=27.8000)','(mark.chosen<26.6 || mark.chosen>27.8)')
    reach='27.2750'if method=='float' else '27.8-std::clamp(mark.dispersal,0.,article::half)'
    if method=='median':
        reach='27.8-std::clamp((2.*tripod::avg(mark.cumulative)-tripod::max3(mark.cumulative)-tripod::min3(mark.cumulative))/mark.samples,0.,article::half)'
    if method=='radius':
        reach='27.8-std::min(article::half,std::max(tripod::max3(mark.cumulative)-tripod::avg(mark.cumulative),tripod::avg(mark.cumulative)-tripod::min3(mark.cumulative))/mark.samples)'
    k='''                                  <<','<<mark.chosen<<','<<27.8000<<std::endl;
                            shoulder=j+3;
                            mark.chosen=27.8000;'''
    s=once(s,k,'''                                  <<','<<mark.chosen<<','<<reach<<std::endl;
                            shoulder=j+3;
                            mark.chosen=reach;''')
    k='                            mark.high=1.;'
    return once(s,k,k+'''
                            // Do not drive the normal high grip all the
                            // way down when one fingertip cannot confirm
                            // contact on more than half of the lip samples.
                            const double reach=2*three_positive>mark.samples?27.8:''' + reach + ';')

def sector(s,half=False):
    """Exchange the leading pad when touch support is ambiguous. Use the
    existing open settling and return, never twist under measured load."""
    note='        tripod::V aperture{};'
    s=once(s,note,note+'''
        int three_positive=0;
        double reassignment=0.;''')
    k='                const bool settling=mark.phase==2.;'
    s=once(s,k,k+'\n                const double samples_before=mark.samples;')
    k='                                            f[2]-reference.ref_f,delivered);'
    s=once(s,k,k+'''
                if(mark.samples>samples_before && tripod::min3(bridge.smooth)>.5*flexion::quant)
                    ++three_positive;''')
    k='''                if(shoulder==j+3 && mark.phase==3. && delivered &&
                    !reg.active && !bridge.bad && !mark.reject){'''
    return once(s,k,'''                if(settling && mark.phase==3. && shoulder==j+3 && channel.valid &&
                   !reg.active && !bridge.bad && !mark.reject && mark.samples>0. &&
                   2*three_positive<=mark.samples && tripod::max3(bridge.smooth)<bridge.band() &&
                   tripod::min3(bridge.smooth)>-bridge.band()){
                    // A 15 degree step cyclically exchanges pad roles
                    // on an eight-sector collar, without reading a key angle.
                    const double step_angle=360./(3.*8.)*rad;
                    const auto* arm=p.servo.m;
                    const auto* soft=arm->numeric_data+arm->numeric_adr[mj_name2id(arm,mjOBJ_NUMERIC,"soft_rad")];
                    const double edge=steering[0]==2.?.5*table[COL*(j+3)+2]*rad:28.*rad;
                    const double goal=start[5]+step_angle;
                    if(std::abs(goal-channel.center)<=edge &&
                       p.servo.enc->qpos[6]-step_angle>=soft[12]+4.*rad)
                        reassignment=step_angle;
                }
                if(reassignment>0. && !reg.active && !bridge.bad)
                    a.goal[5]=start[5]+reassignment*smooth((age-mark.timing)/2.25);
'''.replace('360./(3.*8.)*rad;', '360./(3.*8.)*rad*.5;'if half else '360./(3.*8.)*rad;')+k)

def orient(s):
    """Correct differential contact height on the unused lateral axes
    of the wrist, about its nominal contact centre. Retain the original
    axial transfer loop and probe. Use measured lip contacts alone."""
    k='                auto target=channel.command(a.goal,blend);'
    return once(s,k,k+'''
                if(mode==5 && flat && held_pressure>0. && test.active && !reg.active &&
                   !bridge.bad && channel.valid && mark.samples>=60. && !mark.reject &&
                   mark.minB<=.5*flexion::quant){
                    // Fit the tilt vector to three height residuals. A
                    // small rotation changes a pad height by y*wx-x*wy.
                    tripod::V tilt{};
                    for(int c=0;c<3;++c){
                        const double dh=(mark.cumulative[c]-tripod::avg(mark.cumulative))/mark.samples;
                        tilt=tripod::sum(tilt,tripod::scale(-2.*dh/(3.*tripod::radius),tripod::t[c]));
                    }
                    const double blend_in=smooth(age/(.5*transfer_j::move_s));
                    const double blend_out=transition.drain?smooth((step-transition.trigger)*dt/.6):0.;
                    const double gain=blend_in*(1.-blend_out)*std::min(1.,rad/std::max(1.e-9,tripod::norm(tilt)));
                    Vec pivot{};pivot[2]=42.6;
                    Vec axis{};axis[3]=gain*tilt[0];axis[4]=gain*tilt[1];
                    const auto q=Pose::from(pivot);
                    const auto adjust=q*Pose::from(axis)*q.inverse();
                    const auto t=Pose::from(channel.offset);
                    auto offset=(Pose::from(target)*t.inverse()*adjust*t).values();
                    offset[5]+=2.*M_PI*std::nearbyint((target[5]-offset[5])/(2.*M_PI));
                    target=offset;
                }''')
