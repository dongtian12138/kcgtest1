// Digital acquisition shared with the original comparator. Bending moments
// are in N m. The allocation and alarm logic live in load_guard.hpp.
#pragma once
#include <array>
#include <algorithm>
#include <cmath>
#include <stdexcept>
namespace flexion {
using Tri=std::array<double,3>;
using Six=std::array<double,6>;
inline double low(const Tri& x){return *std::min_element(x.begin(),x.end());}
inline double top(const Tri& x){return *std::max_element(x.begin(),x.end());}
inline double mean(const Tri& x){return (x[0]+x[1]+x[2])/3.;}
constexpr double rad=.0235,grip_mu=.45;
// Mid-width of the nominal 20.33 mm ring: the hand has shifted by
// 25 mm from the body grasp. The cross-axis arm is projected from the
// pivot circle to the 23.46 mm ring. These are model scales, not metrology.
constexpr double reach=.1225, lateral=.033, lever=.162;
constexpr double damping=2., stiffness=120., proof_reference=4.;
// Compliance varies across the hardware envelope. A fixed error based
// on one actuator's stiffness starves compliant fingers. Bound only the
// maximum stored command displacement at the soft end. Common-load
// planning reserves damping, one position bin and scale uncertainty.
// Preserve the reference proof pulse. The drive itself is capped at 3.888 Nm.
constexpr double available=(proof_reference-.070*damping-.001*1.2*stiffness)/1.03;
constexpr double quant=.010,noise=.030;
inline double assist(){
    // Derived from the nominal grip friction cone and thread slope. This is
    // a design load, not a measurement of the embedded load.
    constexpr double tangent=.00762/(2.*3.141592653589793*.020);
    constexpr double k=.020*(grip_mu+tangent)/(1.-grip_mu*tangent);
    constexpr double b=grip_mu*.078/lever;
    const double C=3.*grip_mu*available/lever;
    return C/(1.-b*b)*(b+k/rad/std::sqrt(1.-b*b+k*k/(rad*rad)));
}
struct Channel {
    Tri zero{},ss{},mean0{},sigma{noise,noise,noise},raw{},smooth{};
    int n=0,last=-1;bool ready=false,bad=false;
    void observe(const Tri& sample,int no,bool open){
        if(no<=last||no-last>6)bad=true;
        last=no;
        if(open)++n;
        for(int k=0;k<3;k++){
            auto x=sample[k];
            if(!std::isfinite(x)||std::abs(x)>=8.)bad=true;
            if(!std::isfinite(x))x=0.;
            if(open){
                double delta=x-mean0[k];
                mean0[k]+=delta/n;ss[k]+=delta*(x-mean0[k]);
            }
            raw[k]=x-zero[k];
            smooth[k]+=(raw[k]-smooth[k])/(1.+.025*240.);
        }
    }
    void tare(){
        if(n<20)throw std::runtime_error("missing finger zero");
        for(int k=0;k<3;k++){
            smooth[k]+=zero[k]-mean0[k];zero[k]=mean0[k];
            sigma[k]=std::max(noise,std::sqrt(ss[k]/(n-1)));
        }
        ready=true;n=0;mean0={};ss={};
    }
    double band()const{return 3.*top(sigma)+.5*quant;}
};
} // namespace flexion
