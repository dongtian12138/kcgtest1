#pragma once
#include <cmath>
#include <algorithm>
#include <stdexcept>
namespace j599 {
// Predictor for an integrator that can advance the COMPLETE constrained state.
// mm, mm/s, mm/s^2, s. Positive gap is separation. No position correction,
// artificial motion bound or added stiffness. "speed" and "accel" are bound
// estimates for relative normal closure over the next step, never limits.
// A caller with no certified bound can simply use tau/n everywhere.
struct ContactClock{
    double tau=.0004;
    int n=32;
    double window=.025;     // query radius, not a repulsive margin
    double contact=0.;      // use .002 solely for a previous-model comparison
    double dt(double remainder,double gap,double speed,double accel) const{
        if(!(remainder>0.)||speed<0||accel<0||!std::isfinite(speed+accel))throw std::invalid_argument("step or closure estimate");
        if(n==0)return remainder;
        // n<0: error-oriented refinement. Allow |n| nanometres of predicted
        // closure on the first loaded step. Once loaded, bound the velocity
        // error scale with v*dt^2/tau and the time-constant resolution.
        if(n<0){
            double tol=-n*1.e-6;
            double d=std::min(window,gap)-contact;
            double limit=std::min(remainder,.25*tau);
            double bound=std::max(0.,speed)+std::max(0.,accel)*limit;
            auto travel=[&](double length){return 2*length/(std::sqrt(speed*speed+2*accel*length)+speed+1.e-24);};
            if(d>0)return std::min(remainder,travel(std::max(d,tol)));
            double resolution=std::sqrt(tau*tol/(1.e-12+bound));
            return std::min(limit,resolution);
        }
        double least=tau/n;
        if(remainder<=least)return remainder;
        if(speed<0 || accel<0 || !std::isfinite(speed+accel))throw std::invalid_argument("bound");
        double d=std::min(window,gap)-contact;
        if (d<=.00005)return least;
        double hit=2*d/(std::sqrt(speed*speed+2*accel*d)+speed+1.e-24);
        // One damping-time resolution on approach. Free flight can use the outer step.
        return std::min(remainder,std::max(least,hit));
    }
};
}
