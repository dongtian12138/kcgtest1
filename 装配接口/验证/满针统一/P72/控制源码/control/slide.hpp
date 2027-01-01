// Balance the bearing surface while turning. No body, key or line pose.
#pragma once
#include "center.hpp"
namespace connector {
struct Rim {
    Six idle{},deepest{};
    bool recorded=false;
    double price=0.;

    // Update the disturbance only in the unloaded test. A side contact
    // under pressure must never become the next idle reference.
    void rest(const Monitor& m){idle=m.filtered;}

    void balance(const Monitor& m,const NoiseFloor& s,const Six& cmd,
                 double spin,double age,Six& v,Six& centre){
        const auto& b=m.bounds;
        const double dt=m.dt;
        if(age<2.*b.sense_time || std::abs(spin)*b.sense_time<.5*.1*deg ||
           m.axial()<std::max(.5*b.seek_n,3.*s.sd(2)))return;
        const double dir=std::copysign(1.,spin);
        // With normal load at a low spot a on the annulus, the reaction
        // to sliding is -sign(omega) mu N J a / |a|, J a = (-ay,ax).
        // Its resultant cannot exceed the measured opposing torque/radius.
        // A fixed hook or a one-sided lead also produces lateral reaction;
        // do not allocate that entire signal to tangential friction.
        // Rotate the correction with the hand. In the gap the plate
        // normal is almost fixed in hand coordinates. The observer only
        // needs to correct drift relative to this transported estimate.
        v[3]=-spin*cmd[4];
        v[4]=spin*cmd[3];
        const double drag=std::max(0.,-dir*(m.mean[5]-idle[5]));
        const double quiet=3.*std::hypot(s.sd(0),s.sd(1));
        const double scale=drag/Center::R;
        const double available=std::max(0.,scale-quiet);
        const double fx=m.mean[0]-idle[0],fy=m.mean[1]-idle[1];
        const double side=std::hypot(fx,fy);
        const double weight=side>quiet && side<=scale+2.*quiet?
                           std::min(available,side-quiet)/side:0.;
        // In the local XYZ convention the projected normal is (ry,-rx).
        // The tilt update therefore uses sign(omega)*f, not a yaw bias.
        // A rim moving in z must remain slower than the axial follower.
        const double gain=std::min(b.tilt_rate,.5*b.feed/Center::R);
        const double tau=Center::R*std::abs(spin)/b.xy_rate;
        const double step=dt/(std::max(tau,1.)*b.sense_time*8.+dt);
        for(int k=0;k<2;k++){
            const double u=(k?fy:fx)*weight;
            v[k]-=.75*u;
            v[3+k]+=dir*gain*u/std::max(scale,.01);
            // Relieve lateral bias if the measured reaction cannot be
            // sustained by a sliding lip. Displacements remain bounded.
            if(side>scale+quiet)centre[k]+=step*(cmd[k]-centre[k]);
        }
        // The convex support-envelope minimum corresponds to the
        // greatest settled penetration. A response that moves the rim up
        // instead of down is rejected. The saved inclination is a vector
        // in the rotating hand, not in the fixed wrist axes.
        auto basis=[](const Six& q,int j){
            const double c=std::cos(q[5]),s=std::sin(q[5]);
            return j ? -s*q[3]+c*q[4] : c*q[3]+s*q[4];
        };
        if(std::abs(m.mean[2]-b.seek_n)<.45*b.seek_n){
            if(!recorded || cmd[2]<price){deepest=cmd;price=cmd[2];recorded=true;}
            // Slow release of the datum after one pilot clearance
            // of hand travel. A permanent maximum would freeze creep.
            price+=dt*.10*std::abs(spin)/(2.*M_PI);
        }
        if(recorded && cmd[2]>price+.05){
            const double x=basis(deepest,0),y=basis(deepest,1);
            const double c=std::cos(cmd[5]),s=std::sin(cmd[5]);
            v[3]=-spin*cmd[4]+(c*x-s*y-cmd[3])/(4.*b.sense_time);
            v[4]= spin*cmd[3]+(s*x+c*y-cmd[4])/(4.*b.sense_time);
        }
        // Preserve the same 1 degree monitor, including quantisation.
        const double bound=deg*(1.-std::sqrt(2.)*.1);
        const double a=cmd[3]+dt*v[3],c=cmd[4]+dt*v[4],n=std::hypot(a,c);
        if(n>bound){
            v[3]=(a*bound/n-cmd[3])/dt;v[4]=(c*bound/n-cmd[4])/dt;
        }
    }
};
}
