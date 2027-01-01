// E. Transfer axial support to the threaded pair while retaining a light
// forward effort, then test under low thrust without deliberately backing off.
// Inputs: timestamped delivered wrist readings, FK encoder displacements,
// the open-hand zero reference and previous commands. No contact labels.
#pragma once
#include <array>
#include <algorithm>
#include <cmath>
namespace seat_proof {
constexpr double radian=3.14159265358979323846/180.,pitch=360./96.;
struct Window {
    int n=0;
    double force=0.,torque=0.,z=0.,roll=0.,s2=0.,t2=0.;
    void sample(double f,double m,double axial,double a){
        double d=f-force,delta=m-torque;
        ++n;
        force+=d/n;torque+=delta/n;z+=(axial-z)/n;roll+=(a-roll)/n;
        s2+=d*(f-force);t2+=delta*(m-torque);
    }
    double noise_M()const{return std::sqrt(std::max(0.,t2)/std::max(1,n-1));}
    double noise_F()const{return std::sqrt(std::max(0.,s2)/std::max(1,n-1));}
};
struct Cycle {
    // Hold forward while removing external thrust. Return to the higher
    // torque only after the light-load measurement has actually settled.
    // This is a deadline, not an assumed time of contact.
    static constexpr double unload=2.,latest=5.,tail=1.60,span=latest+tail;
    double return_time=0.,stable=0.,force_band=.5;
    bool challenge=false;
    bool quiet=false;
    double z0=0.,phi0=0.,bias_f=0.,bias_m=0.,cap=0.,arc=0.;
    double wanted_f=0.,wanted_m=0.,peak=0.;
    double hold=.55,rise=.485,gain_z=.38,max_vz=5.,max_out=5.,max_rate=4.;
    int step=0;Window start{},free{},driven{},rest{},last{},light{};
    void begin(const std::array<double,6>& c,double f,double m,double available,double initial){
        *this=Cycle{};z0=c[2];phi0=c[5];bias_f=f;bias_m=m;
        cap=std::min(available,pitch);arc=initial;
    }
    static double ease(double x){
        x=std::clamp(x,0.,1.);return x*x*x*(10.+x*(-15.+6.*x));
    }
    double drive(double dt,double force,double moment,std::array<double,6>& c,double z,double roll){
        const double t=++step*dt;
        const double F=force-bias_f,T=moment-bias_m;
        // Subtract the local open-hand reference. Move outward under positive
        // axial reaction; small inward corrections are allowed up to the initial pose.
        const double vz=std::clamp(gain_z*(F-wanted_f),-max_vz,max_vz);
        c[2]=std::clamp(c[2]+dt*vz,z0,z0+max_out);
        // A guarded positive ramp preserves the transmission direction.
        // Step inside the measured friction capacity instead of asking for
        // a higher torque from a possibly saturated grip. The target never
        // changes sign. Compare the low window with both identical endpoints.
        const double lighter=.5*rise;
        if(t>=unload+.80 && return_time==0.){
            const bool calm=std::abs(F)<=force_band && T>0. && std::abs(T-lighter)<.5*lighter;
            stable=calm?stable+dt:0.;
            if(stable+1.e-10>=.20 || t>=latest){
                return_time=t;quiet=stable+1.e-10>=.20;
            }
        }
        wanted_m=hold+(lighter-hold)*(ease((t-unload)/.35)-(return_time?ease((t-return_time)/.35):0.));
        // A position hold alone can reverse actual torque when axial load is
        // removed. Close the loop right through the change in load path.
        // Close the torque deficit directly during the return to load.
        // Tracking lag is an elastic response, not a negative torque input.
        // The measured return, pitch cap and drift veto are independent.
        const double rate=challenge && return_time>0. ?
            std::clamp((wanted_m-T)*2.*max_rate/std::max(.10,hold-lighter),0.,max_rate):
            std::clamp((wanted_m-T)*6.+(c[5]/radian-roll),0.,max_rate);
        (void)z;
        double plus=std::clamp((phi0-c[5])/radian+rate*dt,0.,cap);
        c[5]=phi0-plus*radian;
        return plus;
    }
    void sample(double dt,double f,double m,double z,double roll){
        const double t=step*dt;
        const double F=f-bias_f,T=m-bias_m;
        peak=std::max(peak,T);
        if(t<=.12)start.sample(F,T,z,roll);
        if(t>unload-.2&&t<=unload)free.sample(F,T,z,roll);
        if(t>=unload+.80 && return_time==0.){
            if(stable<=0.)light={};
            else light.sample(F,T,z,roll);
        }
        if(return_time>0.){
            // Integer offsets avoid boundary dependence on absolute time.
            const int u=step-int(std::lround(return_time/dt));
            if(u>int(std::lround(.75/dt))&&u<=int(std::lround(1./dt)))driven.sample(F,T,z,roll);
            if(u>int(std::lround(1.2/dt))&&u<=int(std::lround(1.4/dt)))rest.sample(F,T,z,roll);
            if(u>int(std::lround(1.4/dt)))last.sample(F,T,z,roll);
        }
    }
};
}
