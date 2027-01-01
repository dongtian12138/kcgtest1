// Conservative screening of observable angular motion. The previous
// kinematic feed remains responsible for path planning. This independent
// witness may veto a late test. Neither quantity measures nut rotation.
#pragma once
#include "grip_bridge.hpp"
namespace flexion {
struct Flow {
    double accepted=0.,origin=0.,seen=0.,visible=0.,loading=0.,worst=0.;
    int n=0,excluded=0;
    void begin(){
        n=excluded=0;origin=seen=visible=loading=worst=0.;
    }
    void observe(double phi,double f,double m,double sf,double sm,const Channel& b){
        if(!n++)origin=phi;
        const double before=seen;seen=std::max(seen,origin-phi);
        // Do not count elastic take-up during the first staggered tooth.
        const double slack=360./96.;
        const double delta=std::max(0.,seen-std::max(before,slack));
        if(delta<=0.)return;
        // Worst geometric leverage within the nominal 20.33 mm band.
        // Scalar Coulomb budget with measured bending and transmitted load.
        // Below the budget is a necessary condition, never proof of sticking.
        double normal=(3.*(mean(b.smooth)-b.band())/1.03+lateral*(f-3.*sf))/(reach+.0102);
        double demand=std::hypot(std::abs(f)+3.*sf,(std::abs(m)+3.*sm)/rad);
        double capacity=grip_mu*std::max(0.,normal);
        worst=std::max(worst,demand/std::max(.01,capacity));
        if(demand>=capacity || low(b.smooth)<=b.band()||m<=3.*sm||b.bad){++excluded;return;}
        visible+=delta;
    }
    void finish(double model_turn,double wrist,double sign){
        loading=sign<0.?-std::abs(wrist):std::min(visible,std::max(0.,model_turn));
        accepted=std::max(0.,accepted+loading);
    }
    double mm()const{return accepted*(7.62/360.);}
    static double minimum(double flex){
        // Nominal body remaining travel at handoff, less the entire float
        // and the two opposite ends of the wrist compliance interval.
        return std::max(0.,14.605-7.85-1.05-2.*flex);
    }
    bool plausible(double flex)const{return mm()>=minimum(flex);}
};
}
