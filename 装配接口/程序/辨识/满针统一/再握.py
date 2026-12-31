"""Deliberately separate the rapid change of grip stiffness from
retaining a tactile pose. No solver pose or hidden torque enters either."""
from 指令 import once
def recovery(s):
    # Store a pose only after a controlled motion across one flute plus
    # the two-encoder margin. All sensors remain on the original clocks.
    k='        double wrist=0.;'
    s=once(s,k,k+'''
        double origin=0.,usable_angle=0.,best_margin=0.;
        int continuous=0;
        double trail[24]{},sum_margin=0.;
        void landing(const tripod::Estimate& e,double roll,double torque,
                     double threshold,double margin){
            double spare=1.e9;
            for(int i=0;i<3;++i)
                spare=std::min(spare,e.side[i]-tripod::mu*e.normal[i]);
            if(torque<=threshold || spare<=margin){
                continuous=0;sum_margin=0.;return;
            }
            if(!continuous)origin=roll;
            double &old=trail[continuous%24];
            if(continuous>=24)sum_margin-=old;
            old=spare;sum_margin+=spare;
            ++continuous;
            if(continuous>=24 && origin-roll>=(1.98+.20)*rad && sum_margin/24.>best_margin){
                best_margin=sum_margin/24.;usable_angle=roll;
            }
        }''')
    k='            if(positive>=24 && !lost){'
    s=once(s,k,'''            if(!lost)landing(e,roll,observed,service,noise);
'''+k)
    k='            if(probe_ticks>=24){'
    s=once(s,k,'            landing(e,roll,torque,service,noise);\n'+k)
    k='        std::array<double,COL> rewind{};'
    s=once(s,k,'''        // In the ordinary rewind the alarm may still be latched.
        // A new bearing command is allowed only AFTER physical release
        // and a verified zero when the wrist is still raised.
        const bool rearmeas=mode==2 && engaged && channel.valid && reg.off_crown &&
              reg.quiet>=20. && !reg.active && !bridge.bad && mark.bearing &&
              tripod::max3(bridge.smooth)<.13 && tripod::min3(bridge.smooth)>-.13 &&
              j+5<count && table[(j+2)*COL]==12. && table[(j+5)*COL]==6. && table[(j+5)*COL+2]>0.;
        std::array<double,COL> correction{};
        if(rearmeas){
            const auto* arm=p.servo.m;
            const auto* soft=arm->numeric_data+arm->numeric_adr[mj_name2id(arm,mjOBJ_NUMERIC,"soft_rad")];
            const double now=(a.goal[5]-channel.center)/rad,q=p.servo.enc->qpos[6];
            const double span=table[(j+5)*COL+2];
            const double half=steering[0]==2.?.5*span:28.;
            const double left=std::max(-half,now-(soft[13]-q)/rad+4.);
            const double right=std::min(half,now+(q-soft[12])/rad-4.);
            // Prefer the same digit ordering. A previous tangentially
            // loaded contact releases roughly one half-groove in approach.
            const double section=360./8.;
            const double preferred=touch.best_margin>0.?
                (touch.usable_angle-channel.center)/rad+.5*1.98:now-section/6.;
            double theta=preferred+section*std::floor((right-preferred)/section);
            const double low=left+std::min(12.+last_unload[10],span);
            if(theta<low && right>=low)theta=std::clamp(now-section/6.,low,right);
            if(theta>=low && theta<=right){
                window_start=channel.center+theta*rad;
                std::copy_n(r,COL,correction.begin());
                correction[1]=std::max(r[1],std::abs(theta-now)/30.);
                r=correction.data();N=std::lround(r[1]/dt);
            }else window_start=a.goal[5];
        }
'''+k)
    k='                a.carried=load+ramp*(r[5]-load);'
    s=once(s,k,k+'''
                if(rearmeas && !reg.active && !bridge.bad){
                    a.goal[5]=start[5]+ramp*(window_start-start[5]);
                    if(i+1==N && std::abs(window_start-start[5])>.20*rad &&
                       tripod::max3(bridge.smooth)<.13 && tripod::min3(bridge.smooth)>-.13)
                        reg.off_crown=0.;
                }''')
    # Latch exactly once. Do not flip a recovery command back to the same
    # grip at the next solver substep. Do not open under that condition.
    k='                const bool done=mark.sample(dt,age,sensor.q[2],finger_packet,bridge.smooth,bridge.raw,'
    s=once(s,k,'                const auto previous_phase=mark.phase;\n'+k)
    k='                // Change the grip before the first stroke that can enter'
    s=once(s,k,'                if(mark.phase==2. && previous_phase!=mark.phase){\n'+k)
    k='                if(shoulder==j+3 && mark.phase==3. && delivered &&'
    s=once(s,k,'                }\n'+k)
    return s

def unwrap(s):
    # The measured azimuth of a grip is not the direction of the last
    # turn. When the previous forward stroke started to the left of the
    # cable centre, retain the same supported phase selection procedure.
    # Leave an explicit reverse or a protective retreat alone.
    k='            else if(rescue.shift==0. && grasp_pose[5]<channel.center)sense=-1.;'
    return once(s,k,'''            else if(rescue.shift==0. && grasp_pose[5]<channel.center &&
                    !(touch.useful && mark.high && mark.bearing && channel.valid &&
                      !reg.active && !reg.off_crown && !bridge.bad))sense=-1.;''')

def axial_search(s):
    # On observed loss of a previously transmitting grip, change the
    # landing height by the registered half end travel. The load test,
    # retraction and clearance verification are identical at both heights.
    z='(27.8000+article::half)'
    s=once(s,'(mark.chosen==26.6||mark.chosen==27.8000)','(mark.chosen==26.6||mark.chosen==27.8000||mark.chosen=='+z+')')
    s=once(s,'(mark.chosen!=26.6 && mark.chosen!=27.8000)','(mark.chosen!=26.6 && mark.chosen!=27.8000 && mark.chosen!='+z+')')
    k='                    loaded<<j<<'
    s=once(s,k,'''                    const double level=27.8+(touch.useful && touch.lost?article::half:0.);
'''+k)
    s=once(s,'<<27.8000<<std::endl;','<<level<<std::endl;')
    return once(s,'                    mark.chosen=27.8000;', '                    mark.chosen=level;')

def longest(s):
    # The 120-degree tripod on eight 45-degree sectors gives a 15-degree
    # family of equivalent permutations, not equivalent contacts. Re-enter
    # the longest legal sector and require a fresh three-pad measurement.
    s=unwrap(s)
    k='''                        const double full=360./8.;
                        prefer=saved+full*std::floor((hi-saved)/full);'''
    return once(s,k,'''                        prefer=saved+spacing*std::floor((hi-saved)/spacing);''')
