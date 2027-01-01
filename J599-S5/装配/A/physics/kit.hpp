// Plant-side transmission. The user-facing motion remains joint position.
// One shared palm input. Three 13:52, single-start 60:1 reductions.
// Force/torque in the solver uses kg, mm, s. No motor current is observed.
#pragma once
#include <mujoco/mujoco.h>
#include <cmath>
#include <cstdlib>
#include <string>
#include <algorithm>
#include <stdexcept>
namespace kit {
inline constexpr int digits[]={9,13,18}, flex[]={8,12,17}, rods[]={11,15,20}, carriers[]={11,15,20};
inline constexpr double tick=3.14159265358979323846/1440.;
inline constexpr double reduction=240.,palm=200./3.,nominal=.060,peak=.090,eta=.9*.30;
inline constexpr double cap=nominal*reduction*eta; // conservative normal motoring command ceiling
inline constexpr double speed=3.14159265358979323846/3.;
inline constexpr double rpm(double dq){return dq*reduction*30./3.14159265358979323846;}
inline thread_local double prebend[3]{},prevel[3]{},preomega[3]{};
inline void drive(mjModel* m,const mjData*d){
    // Outer position-loop stiffness is referred to the joint in both models.
    // The equivalent motor-side servo is scaled by eta*N^2 for forward drive.
    // No reverse/static efficiency is inferred. A dissipative braking request
    // may oppose motion even at the velocity envelope. Do not clip measured q.
    for(int k=0;k<3;k++){
        const double w=d->qvel[digits[k]];
        prebend[k]=d->qpos[flex[k]];prevel[k]=w;preomega[k]=d->qvel[flex[k]];
        // Saturation follows the smaller of R4's nominal output and
        // nominal-speed/no-load linear motoring envelope. At 60 deg/s
        // the motor is at 2400 rpm. R5's joint rate is an audit criterion.
        const double r=std::min(1.,std::max(0.,(10000.-std::abs(rpm(w)))/6000.));
        auto range=m->actuator_forcerange+2*(8+k);
        range[0]=-cap*1.e6*(w<0?r:1.);
        range[1]= cap*1.e6*(w>0?r:1.);
    }
}
}
