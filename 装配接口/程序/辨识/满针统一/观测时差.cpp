// Diagnostic only. No truth, controller commands or case labels accepted.
// Input is the sequence of Sample structs before Supervisor::update.
// Output is an offline replay of the existing risk and two possible cues.
#include "wrench.hpp"
#include <cstring>

extern "C" int observe(const double* data,int count,double* dest){
    using namespace tripod;
    static_assert(sizeof(Sample)==43*sizeof(double));
    Estimate e{};
    V gap{};W prev{},advance{};double prior=-1.;
    for(int j=0;j<count;j++){
        Sample x;std::memcpy(&x,data+43*j,sizeof(x));
        const V travel=sub(x.old,x.q);
        const bool continued=x.mode==5. && x.proof==1. && prior>=0.;
        gap=(x.index!=prior && !continued)?travel:lowpass(gap,travel,.045);
        prior=x.index;
        e.measure(x,gap);
        // Filter the six slow-channel increments by the time constant
        // of the fast bending estimate. No look-ahead or state forecast.
        for(int i=0;i<6;i++){
            const double step=x.load[i]-prev[i];
            advance[i]+=dt/(.009+dt)*((.045-.009)/dt*step-advance[i]);
        }
        prev=x.load;
        double* out=dest+12*j;
        if(!e.seen){std::fill(out,out+12,0.);continue;}
        auto frame=[&](V u){return apply(rot(x.correction),apply(rot(x.arm),u,true));};
        auto force=frame(xyz(advance));
        auto point=scale(std::min(1.,3./std::max(.01,norm(e.ecc))),e.ecc);
        // Translation along the wrist axis does not change Mz.
        const V moment=sum(frame(rot(advance)),cross(sum(xyz(x.correction),point),force));
        const double common=moment[2]/(3.*radius);
        V radial{};
        for(int i=0;i<3;i++){
            radial[i]=std::max(0.,e.normal[i]+(e.fast[i]-e.smooth[i])/.118);
            force=sub(force,scale(radial[i]-e.normal[i],n[i]));
        }
        for(int i=0;i<3;i++){
            const double y0=e.side[i]+common;
            const double y1=y0+2.*dot(force,t[i])/3.;
            const double z=radial[i]*radial[i]+e.axial[i]*e.axial[i];
            out[i]=e.risk[i];
            out[3+i]=std::sqrt(z+y0*y0);
            out[6+i]=std::sqrt(z+y1*y1);
            out[9+i]=y1;
        }
    }
    return 0;
}
