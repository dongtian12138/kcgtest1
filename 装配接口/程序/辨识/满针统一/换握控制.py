"""Measured-load handover prior to the first free opening.
The arm's nominal payload/gravity calibration and the previous loaded
tare are available to the existing gravity compensator. No real contact
force, connector pose or scene identifier enters this law."""
from 指令 import once
def variant(s,mode):
    if mode=='spring_fraction':return spring_fraction(s)
    if mode=='tail_slide':return slip_transfer(s)
    if mode in ('zero_gap','soft_transfer'):return reduce_storage(s,mode=='soft_transfer')
    if mode not in ('give','gentle','follow'):raise KeyError(mode)
    k='        double load=a.carried;'
    s=once(s,k,k+'''
        // Re-express the predicted free-hand reaction in the same frame
        // as the wrist zero acquired while carrying this object.
        const bool exchange_body=mode==2 && !engaged && load>0. && j>=2 && table[(j-2)*COL]==1.;
        double supported_zero=0.,residual_load=0.;
        if(exchange_body){
            const auto& robot=p.servo;
            const auto g=scale(.001,v3(robot.m->opt.gravity));
            const double weight=-robot.m->body_mass[robot.tool]*map3(transpose(robot.home.r),g)[2];
            supported_zero=weight-a.bias[2];
            residual_load=std::max(0.,a.low[2]-supported_zero-3.*std::max(.05,reference.sf));
        }''')
    # First control: hold for the same total time but ease the loss of
    # the grip while there is no equivalent passive support.
    if mode in ('gentle','follow'):
        k='                // Smooth controlled opening and transfer of expected payload compensation.'
        s=once(s,k,'''                if(exchange_body && residual_load>0. && !reg.active && !bridge.bad){
                    // Normalised time-squared has zero velocity at opening
                    // and retains the existing end time and position.
                    const double u=std::clamp(age/r[1],0.,1.);
                    ramp=smooth(u*u);
                }
'''+k)
    if mode in ('give','follow'):
        k='                a.carried=load+ramp*(r[5]-load);'
        s=once(s,k,'''                if(exchange_body && residual_load>0. && !reg.active && !bridge.bad &&
                   tripod::min3(bridge.smooth)>bridge.band()){
                    const double* approach=table+(j-2)*COL;
                    // Remove stored pressure while all three digits support
                    // the carried body. No inferred progress or opening vote.
                    const double excess=f[2]-supported_zero-3.*std::max(.05,reference.sf);
                    const double vz=std::clamp(.26*excess,0.,approach[4]);
                    a.goal[2]=std::min(start[2]+article::half,a.goal[2]+dt*vz);
                }
'''+k)
    return s

def reduce_storage(s,feedback=True):
    # First release force at the measured joint positions. Then open
    # for the measured rim passage. Keep the original allotted time.
    s=variant(s,'gentle')
    i=s.index('                if(exchange_body && residual_load>0.')
    j=s.index('                a.carried=load+ramp',i)
    k='        double load=a.carried;'
    control='''                if(exchange_body && residual_load>0. && !reg.active && !bridge.bad){
                    const double separation=.5*r[1];
                    if(age<=separation){
                        // The equilibrium angle at negligible stored
                        // torque is the observed Hall angle. Release
                        // stored closure without adding new pressure.
                        if(delivered)for(int k=0;k<3;++k){
                            const double travel=std::max(0.,previous_command[k]-finger_packet[k]);
                            const double loss=std::min(.12,travel/(4.*.045));
                            a.digits[k]=previous_command[k]-tripod::dt*loss;
                        }
                        gentle=a.digits;
'''
    if feedback:
        control+='''                        // Remove the measured contact bias before
                        // releasing the remaining jaw torque.
                        const double* in=table+(j-2)*COL;
                        const double level=3.*std::max(.05,reference.sf);
                        const double assisted=f[2]-supported_zero-level;
                        if(tripod::max3(bridge.smooth)>bridge.band()){
                            const double relief=std::clamp(1.6*assisted,0.,in[4]);
                            a.goal[2]=std::min(start[2]+article::half,a.goal[2]+dt*relief);
                            for(int h=0;h<2;++h)
                                a.goal[h]+=dt*in[6]*(f[h]-.35*(a.goal[h]-start[h]));
                        }
'''
    control+='''                    }else{
                        const double sweep=smooth((age-separation)/(r[1]-separation));
                        for(int k=0;k<3;++k)
                            a.digits[k]=gentle[k]+sweep*(std::min(gentle[k],r[k+2])-gentle[k]);
                    }
                }else for(int k=0;k<3;k++){
                    const double aim=engaged?std::min(old[k],r[k+2]):r[k+2];
                    if(!reg.active)a.digits[k]=old[k]+ramp*(aim-old[k]);
                }
'''
    s=s[:i]+control+s[j:]
    return once(s,k,k+'\n        auto gentle=old;')

def slip_transfer(s):
    # Unscored geometry/force feasibility screen. Does a low squeeze
    # allow a supported axial shift from the tail towards the collar?
    # This experiment ends before the regular release schedule.
    s=variant(s,'gentle')
    k='        const bool exchange_body='
    s=once(s,k,'''        if(!std::getenv("J35_LAST_SLICE"))throw std::runtime_error("contact experiment only");
        bool slide_cut=false;
'''+k)
    k='        const int planned_steps=N;'
    s=once(s,k,'''        const bool sliding=exchange_body && residual_load>0.;
        if(sliding)N=std::lround((r[1]+3.)/dt);
'''+k)
    i=s.index('                if(exchange_body && residual_load>0.')
    j=s.index('                a.carried=load+ramp',i)
    s=s[:i]+'''                if(sliding && !reg.active && !bridge.bad){
                    if(tripod::max3(reg.model.risk)>tripod::limit ||
                       tripod::max3(bridge.smooth)>1.75 || std::abs(f[2]-supported_zero)>10.)
                        slide_cut=true;
                    if(!slide_cut){
                        if(delivered)for(int k=0;k<3;++k){
                            const double gap=previous_command[k]-finger_packet[k];
                            const double desired=.16282*1.85/120.;
                            const double remove=std::clamp((gap-desired)/.12,0.,.07);
                            a.digits[k]=previous_command[k]-tripod::dt*remove;
                        }
                        const double unloaded=1.-smooth(age/.8);
                        const double target=(1.-unloaded)*3.5;
                        const double rate=std::clamp(.75*(target+supported_zero-f[2])+
                                    .65*(a.goal[2]-sensor.q[2]),-.55,2.);
                        if(age>.4)a.goal[2]=std::clamp(a.goal[2]-dt*rate,start[2]-4.22,start[2]);
                    }else{
                        for(int h=0;h<3;++h)
                            a.digits[h]=std::min(a.digits[h],std::max(r[h+2],previous_command[h]-dt*.12));
                    }
                }else for(int k=0;k<3;k++){
                    const double aim=engaged?std::min(old[k],r[k+2]):r[k+2];
                    if(!reg.active)a.digits[k]=old[k]+ramp*(aim-old[k]);
                }
'''+s[j:]
    return s

def spring_fraction(s):
    # Isolate one hypothesis. Release at equal fractional unloading of
    # the drive springs, not equal fractions of total joint excursion.
    s=variant(s,'gentle')
    k='        const bool exchange_body='
    s=once(s,k,'''        tripod::V take_up{};
        double shared=0.;
'''+k)
    i=s.index('                if(exchange_body && residual_load>0.')
    j=s.index('                a.carried=load+ramp',i)
    return s[:i]+'''                if(exchange_body && !reg.active && !bridge.bad){
                    if(delivered && shared==0. && tripod::min3(bridge.smooth)>bridge.band()){
                        for(int k=0;k<3;++k){
                            const double travel=std::max(1.e-6,old[k]-r[k+2]);
                            take_up[k]=std::clamp((old[k]-finger_packet[k])/travel,0.,.5);
                        }
                        shared=tripod::avg(take_up);
                    }
                }
                for(int k=0;k<3;k++){
                    const double aim=engaged?std::min(old[k],r[k+2]):r[k+2];
                    double alpha=ramp;
                    if(shared>0.) {
                        const double shape=std::min(ramp/shared,(1.-ramp)/(1.-shared));
                        alpha+=shape*(take_up[k]-shared);
                    }
                    if(!reg.active)a.digits[k]=old[k]+alpha*(aim-old[k]);
                }
'''+s[j:]
