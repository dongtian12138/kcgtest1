// Closed-loop proof before final opening. Only causal feedback and command history.
// Runs in the UNSPENT part of the original TURN. Does not enlarge its arc or period.
#pragma once
#include "observer.hpp"
namespace across {
struct Mean {
    int n=0;Packet p{};
    void take(Packet z){
        ++n;
        p.z+=(z.z-p.z)/n;p.roll+=(z.roll-p.roll)/n;
        p.force+=(z.force-p.force)/n;p.moment+=(z.moment-p.moment)/n;
    }
};
struct Proof {
    bool active=false,ran=false,limited=false;
    int start_step=-1,end_step=-1,decision=0,candidate=0;
    int steps=0,total=0;
    double clock=0.,scale=0.,swing=0.,pulse=0.,start_z=0.,start_roll=0.,arc0=0.;
    double preload=0.,rate=0.,low_thrust=0.,target=0.,rise=0.,resist_time=0.,ratio=0.;
    double cap=0.,max_out=0.,gain=0.,level=0.,retreat=0.,motion=0.;
    double peak=-1e9,remain=0.,against=0.,best_against=0.;
    Packet initial{},last{};
    Mean loose{},recovered{},after{};
    std::array<double,3> grip{};
    // A 45 ms low pass takes about 0.18 s to settle to within 2%.
    // Allow 0.2 s each for settling / easing the grip / re-gripping / stabilizing.
    static constexpr double base=.90, tail=.20, minimum=.30;
    static double ease(double x){x=std::clamp(x,0.,1.);return x*x*x*(10.+x*(-15.+6.*x));}
    bool begin(int step,int left,double dt,const double* r,const double* relief,double finger_gap,
               double rot,int why,const Packet& seen,const std::array<double,6>& goal,const std::array<double,3>& digits){
        candidate=why;start_step=step;
        start_z=goal[2];start_roll=goal[5];grip=digits;initial=last=seen;arc0=rot;
        level=finger_gap;low_thrust=r[19];rise=r[7]*.001;resist_time=r[23];ratio=r[22];
        retreat=r[21];target=relief[7]*.001;rate=relief[9];cap=relief[4];max_out=relief[5];gain=relief[3];
        total=std::min(left,int(std::lround((base+.85+tail)/dt)));
        clock=total*dt;const double room=r[2]-rot;
        // The peak slope of a minimum-jerk pulse on [0,1] is 1.875.
        swing=std::min({tooth,room,rate*(clock-base-tail)/1.875});
        if(clock+1e-9<base+minimum+tail || swing<.2 || !(target>0.&&level>0.&&rise>0.&&low_thrust>0.)){
            decision=-1;end_step=step;return false;
        }
        active=ran=true;return true;
    }
    bool update(int step,double dt,bool fresh,Packet seen,std::array<double,6>& command,
                std::array<double,3>& digits,double& rot){
        if(!active)throw std::runtime_error("probe outside candidate");
        const double t=++steps*dt;
        const double velocity=std::clamp((seen.force-low_thrust)*gain,-cap,cap);
        command[2]=std::clamp(command[2]+velocity*dt,start_z,start_z+max_out);
        // Release a quarter of the original actuator deflection, retain the grasp,
        // then restore exactly the same setpoints. Never command more pinch.
        scale=ease((t-.20)/.20)-ease((t-.50)/.20);
        for(int k=0;k<3;k++)digits[k]=grip[k]-.25*level*scale;
        if(t>=.70)digits=grip;
        if(fresh){
            last=seen;
            if(t>=.42&&t<.50)loose.take(seen);
            if(t>=base-.08&&t<base)recovered.take(seen);
            if(t>=clock-.08)after.take(seen);
            if(t>=base){
                peak=std::max(peak,seen.moment);
                against=seen.moment>=rise?against+1./240.:0.;
                best_against=std::max(against,best_against);
                // At least two roll bins before stopping the positive test for torque.
                if(seen.moment>=target&&pulse>=.2)limited=true;
            }
        }
        if(t>=base&&!limited)pulse=swing*ease((t-base)/(clock-base-tail));
        command[5]=start_roll-pulse/to_deg;rot=arc0+pulse;
        if(steps<total)return false;
        active=false;end_step=step;digits=grip;
        if(!loose.n||!recovered.n||!after.n)throw std::runtime_error("short probe windows");
        remain=recovered.p.z-after.p.z;
        motion=recovered.p.roll-after.p.roll;
        // Detect relaxation, recoverable torsional resistance and axial drift separately.
        // These are permissions to use the ordinary release sequence, not labels of seating.
        const double unloaded=low_thrust+.5*std::max(0.,initial.force-low_thrust);
        const bool unloading=std::min(loose.p.force,recovered.p.force)<=unloaded &&
                             after.p.force<=std::max(unloaded,low_thrust+1.);
        const bool held=best_against+1.e-9>=resist_time && after.p.moment>=rise*ratio;
        const bool displaced=std::abs(remain)>retreat+1.e-8 || std::abs(motion)>tooth+.1;
        const bool reacted=peak-loose.p.moment>=.015 || loose.p.moment>=rise;
        decision=!unloading?-2:(!held?-3:(displaced?-4:(!reacted?-5:1)));
        return true;
    }
};
}
