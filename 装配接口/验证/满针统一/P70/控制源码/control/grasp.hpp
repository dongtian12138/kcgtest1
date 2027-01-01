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
    // A 90-degree sweep takes the dressed tail to the transverse
    // direction. Over the next half finger spacing enlarge the open
    // sector by the cylindrical-grip correction, and retain that space.
    double spread=0.,palm=1.2215;
    void aim(double bearing){
        const double x=std::clamp((std::abs(bearing)/deg-90.)/60.,0.,1.);
        spread=std::max(spread,x*x*(3.-2.*x));
        palm=.0005*std::round((1.2215+spread*(75.*deg-1.2215))/.0005);
    }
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
        aim(scan.cmd[5]);
        for(int j=0;j<3;j++){
            // Four-bar closure at the nominal pilot radius. Compensate
            // geometry instead of treating a changing transmission as
            // lost grip. Keep the current slack and drive protections.
            const double geometry=j==1?0.:.0005*std::round(.0033*spread/.0005);
            command[j]=initial[j]+offset+geometry;
        }
    }
};
} // namespace connector
