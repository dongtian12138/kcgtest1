"""A grip is a temporary traction state. Record a pose on the existing
wrist packet, not a collar angle. Its use expires at the next closure.
None of the evidence of seating is inherited."""
from 指令 import once
from 分力 import sustain

def recall(s):
    s=sustain(s)
    k='    GripReserve reserve_guard{};'
    s=once(s,k,k+'''
    // Grip memory is consumed during the open return. Nothing from a
    // preceding action is needed after the next main drive has begun.
    struct LastGrip {
        double wrist=0.;
        bool useful=false,lost=false;
        int positive=0,falling=0;
        void sample(const tripod::Estimate& e,double roll,double observed,
                    double service,double noise,bool met){
            bool share=true;
            for(int i=0;i<3;++i)
                share=share && e.side[i]>tripod::mu*e.normal[i]+noise;
            positive=share && observed>service?positive+1:0;
            if(positive>=24 && !lost){
                wrist=roll;useful=true;
            }
            // A high resistance on one pad is not a three-point hold.
            const double cone=.001*3.*tripod::mu*tripod::radius*tripod::avg(e.normal);
            falling=useful && observed<std::max(cone,service)?falling+1:0;
            if(falling>=24 && !met)lost=true;
        }
    } touch;''')
    s=once(s,'        if(mode==6){grasp_pose=a.goal;recover=false;}',
            '        if(mode==6){grasp_pose=a.goal;recover=false;touch={};}')
    k='                bool reserve=envelope>=r[2]-last_unload[10];'
    s=once(s,k,k+'''
                if(delivered && support && flat && clamp.high.n>=24 &&
                    !reg.active && !bridge.bad && moving>0.)
                    touch.sample(reg.model,sensor.q[5],clamp.high.torque,service(),
                         3.*reference.sm/(tripod::radius*.001),attained());''')
    s=once(s,'                   !carrying && jam<.10 && !reg.active && !bridge.bad &&',
            '                   !carrying && !touch.lost && !attained() && jam<.10 && !reg.active && !bridge.bad &&')
    s=once(s,'                if(support && brake_start<0. && brake_time>0. &&',
           '''                if(support && flat && (touch.lost||attained()))reserve=true;
                if(support && brake_start<0. && brake_time>0. &&''')
    s=once(s,'release.armed=!redistributed&&close&&rotation>0.',
             'release.armed=!touch.lost&&!redistributed&&close&&rotation>0.')
    k='                guards.write((const char*)&rcv,sizeof(rcv));'
    s=once(s,k,'''                // An unloaded digit may not tighten again while its
                // companions recover after loss of traction. All faster
                // release actions and hardware alarms retain priority.
                const bool unwinding=flat && release.station>=0 &&
                    (j==release.station+1 || j==release.station+2) && !release.armed;
                if(unwinding && !reg.active)for(int i=0;i<3;++i)
                    load_report.act[i]=std::min(previous_command[i],load_report.act[i]);
'''+k)
    k='            window_start=channel.center+sense*.5*r[7]*rad;'
    s=once(s,k,k+'''
            if(sense>0. && channel.valid && mark.high && mark.bearing && !reg.active &&
                !reg.off_crown && !bridge.bad && (touch.useful||clamp.challenge.active)){
                // Work only within the registered cable and wrist ranges.
                const auto* arm=p.servo.m;
                const auto* soft=arm->numeric_data+arm->numeric_adr[mj_name2id(arm,mjOBJ_NUMERIC,"soft_rad")];
                const double now=(a.goal[5]-channel.center)/rad,q=p.servo.enc->qpos[6];
                const double edge=steering[0]==2.?.5*r[7]:28.;
                const double hi=std::min(edge,now+(q-soft[12])/rad-4.);
                const double lo=std::max(-edge,now-(soft[13]-q)/rad+4.);
                const double travel=std::min(r[7],12.+last_unload[10]);
                // Returning to the last supported angle is only a prediction.
                // If necessary use an equivalent scallop sector. An
                // unproductive landing changes phase on the next open return.
                if(hi-lo>=travel){
                    const double spacing=360./(3.*8.);
                    const double prev=(grasp_pose[5]-channel.center)/rad;
                    double prefer=touch.useful?(touch.wrist-channel.center)/rad+.5*transfer_j::stroke:
                        prev+.5*spacing;
                    if(!touch.useful && prefer>hi)prefer=prev-.25*spacing;
                    if(prefer<lo+travel)prefer+=spacing*std::ceil((lo+travel-prefer)/spacing);
                    if(prefer>hi)prefer-=spacing*std::ceil((prefer-hi)/spacing);
                    window_start=channel.center+rad*std::clamp(prefer,lo+travel,hi);
                }else if(hi>=lo)window_start=channel.center+hi*rad;
                else throw std::runtime_error("no wrist corridor");
            }''')
    # At recontact recompute the sector even if a test was not executed or
    # an intervening measurement changed classification. Read no prior plan.
    k='        std::array<double,COL> working{};'
    s=once(s,k,'''        std::array<double,COL> bounded{};
        if(mode==6 && engaged && r[2]>0. && channel.valid){
            const auto* arm=p.servo.m;
            const auto* soft=arm->numeric_data+arm->numeric_adr[mj_name2id(arm,mjOBJ_NUMERIC,"soft_rad")];
            const double motor=(soft[13]-p.servo.enc->qpos[6])/rad-4.;
            const double edge=steering[0]==2.?.5*table[j*COL+2]:28.;
            const double available=std::min(motor,edge+(a.goal[5]-channel.center)/rad);
            if(available<r[2]-1.e-8){
                if(available<=last_unload[10])throw std::runtime_error("insufficient measured stroke");
                std::copy_n(r,COL,bounded.begin());
                bounded[1]*=available/r[2];bounded[2]=available;r=bounded.data();N=std::lround(r[1]/dt);
            }
        }
'''+k)
    return s

def preserve(s):
    """Prefer a full repeat of the interrupted band, so that each real
    digit can recontact its own profile. The movable digits and the fixed
    one need not be interchangeable. Include the last rolling test as a
    source of approach orientation only. No seat evidence is carried over."""
    s=once(s,'        int positive=0,falling=0;', '''        int positive=0,falling=0,probe_ticks=0;
        void probe(const tripod::Estimate& e,double roll,double torque,
                   double service,double noise){
            bool available=torque>service;
            for(int i=0;i<3;++i)
                available=available && e.side[i]-tripod::mu*e.normal[i]>noise;
            probe_ticks=available?probe_ticks+1:0;
            if(probe_ticks>=24){wrist=roll;useful=true;}
        }''')
    k='                        test.observe(F,T,packet.roll,bridge.raw);'
    s=once(s,k,'''                        if(flat && !reg.active && !bridge.bad && !test.violation &&
                            test.n<transfer_j::length-24)
                            touch.probe(reg.model,sensor.q[5],T,service(),
                                         3.*reference.sm/(tripod::radius*.001));
'''+k)
    i=s.index('                    double prefer=touch.useful?')
    j=s.index('                    window_start=channel.center+',i)
    s=s[:i]+'''                    double prefer=prev+.5*spacing;
                    if(touch.useful){
                        const double saved=(touch.wrist-channel.center)/rad;
                        const double full=360./8.;
                        prefer=saved+full*std::floor((hi-saved)/full);
                    }else if(prefer>hi)prefer=prev-.25*spacing;
                    if(prefer<lo+travel)prefer+=spacing*std::ceil((lo+travel-prefer)/spacing);
                    if(prefer>hi)prefer-=spacing*std::ceil((prefer-hi)/spacing);
'''+s[j:]
    k='        Vec start=a.goal;'
    return once(s,k,'''        std::array<double,COL> rewind{};
        if(mode==3 && engaged && r[7]>0. && mark.high && touch.useful && channel.valid){
            // Keep the scheduled maximum speed when returning through
            // more than one nominal open-hand sweep.
            const double length=std::abs(window_start-a.goal[5])/rad;
            if(length>r[7]){
                std::copy_n(r,COL,rewind.begin());
                rewind[1]=r[1]*length/r[7];r=rewind.data();
                N=std::lround(r[1]/dt);
            }
        }
'''+k)
