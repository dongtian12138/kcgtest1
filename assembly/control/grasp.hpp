// An optional supervisory loop on three driven finger axes.
// No simulated normal force, cable stiffness or key angle is available.
#pragma once
#include "seek.hpp"
namespace connector {
using Three = std::array<double,3>;
struct GraspGuard {
    Three initial{}, command{};
    double extra=0.,sum=0.;
    int slack=0;
    void begin(const double* target) {
        std::copy_n(target,3,initial.begin());
        command=initial;
    }
    // Only called at the 240 Hz controller boundary, after updating the wrench.
    void observe(Search& scan,const Three& enc) {
        const auto& cfg=scan.cfg;
        if(scan.done())return;
        // A tiny motor-to-output difference alone is not proof of slip.
        // Require persisting near-free closure on a driven axis.
        bool loose=false;
        for(int j=0;j<3;j++) {
            if(!std::isfinite(enc[j])){scan.stop("INVALID");return;}
            loose |= command[j]-enc[j] <= cfg.finger_slack + 1.e-10;
        }
        slack=loose ? slack+1:0;
        if(cfg.finger_slack>0 && slack*cfg.dt>=.05){scan.stop("GRIP_LOSS");return;}
        // Use the maximum of the running low-pass resisting moments.
        // No intentional loosening while an object is being carried.
        if(scan.obs.ready)sum=std::max(sum,std::abs(scan.obs.mean[5]));
        const double target=std::min(cfg.close_limit,cfg.close_preset+cfg.close_gain*sum);
        extra=std::min(target,extra+.020*cfg.dt);
        const double offset=.0005*std::round(extra/.0005);
        for(int j=0;j<3;j++)command[j]=initial[j]+offset;
    }
};
} // namespace connector
