// E: local force statistics and a support-relative capture motion.
// No contact IDs, optical calibration settings or simulator-side data are accessible.
#pragma once
#include "monitor.hpp"
namespace connector {
struct NoiseFloor {
    // Use non-overlapping 0.1 s sensor blocks, not 24 independent observations.
    Six acc{},baseline{},m2{};
    int filled=0,blocks=0;
    void observe(const Sample& p,const Monitor& m) {
        if(m.ready||!m.count)return;
        for(int j=0;j<6;j++)acc[j]+=p.wrench[j];
        if(++filled < int(m.bounds.average_ticks))return;
        ++blocks;
        for(int j=0;j<6;j++){
            const double x=acc[j]/filled,a=x-baseline[j];
            baseline[j]+=a/blocks;m2[j]+=a*(x-baseline[j]);
        }
        filled=0;acc={};
    }
    double sd(int j)const{
        return blocks<2?0.:std::sqrt(std::max(0.,m2[j]/(blocks-1)));
    }
};
// The guide has a 0.38 mm radial lead-in and roughly 0.13 mm radial running clearance.
// A flat face carries axial load with no usable XY direction. A half-millimetre track
// separation covers the mouth with overlap, even if the taper is only partly available.
struct MouthSearch {
    enum Phase {Idle,Return,Land,Scan,Follow};
    Phase phase=Idle;
    double origin_x=0.,origin_y=0.,theta=0.,z0=0.,angle_stopped=0.;
    double timer=0.,since=0.,release_z=0.,exit_radius=0.;
    double saved_z=0.,side_time=0.;
    int attempts=0;
    bool active()const{return phase!=Idle;}
    static constexpr double pitch=.50,b=pitch/(2.*3.14159265358979323846);
    void start(const Six& point,double now){
        if(attempts++==0){origin_x=point[0];origin_y=point[1];theta=0.;}
        phase=Return;timer=0.;since=now;
    }
    // v already contains the normal admittance. Do not use lateral friction on a
    // sliding plane as an estimate of radial direction.
    const char* move(const Monitor& obs,const Six& cmd,const Six& q, const Six& enc,
                     double guiding,double sigma,Six& v){
        const auto& a=obs.bounds;
        const double dt=obs.dt,age=obs.t-since;
        const double r=b*theta;
        const double x=origin_x+r*std::cos(theta),y=origin_y+r*std::sin(theta);
        const auto old=phase;
        side_time=norm(obs.filtered,0)>guiding?side_time+dt:0.;
        // Coulomb drag on a plane under this normal reference is limited.
        // A stronger sustained reaction can be a guide wall. Stop the sweep,
        // return lateral control to admittance, and retest while unloaded.
        if(side_time>.075 && old!=Follow){
            phase=Idle;side_time=0.;return nullptr;
        }
        if(r>1.72||std::hypot(x,y)>1.82)return "MOUTH_RANGE";
        if(old==Return){
            v[0]=(x-cmd[0])/dt;v[1]=(y-cmd[1])/dt;v[2]=0.;
            if(std::hypot(cmd[0]-x,cmd[1]-y)<.006&&std::hypot(enc[0]-x,enc[1]-y)<.15){
                phase=Land;timer=0.;since=obs.t;
            }else if (age>12.)return "MOUTH_RETRACE";
        }else if(old==Land){
            // Reload at zero lateral speed, at the same outward location. Contact
            // depth is measured, never inferred from a calibrated optical height.
            v[0]=v[1]=0.;
            timer=(obs.mean[2]>.5*guiding)?timer+dt:0.;
            if(timer>.40){
                phase=Scan;timer=0.;z0=q[2];saved_z=enc[2];since=obs.t;
            }else if(age>5.){
                phase=Idle;
            }
        }else if(old==Scan){
            const double retreat=z0-q[2];
            const bool opening=obs.mean[2]<guiding-std::max(.4*guiding,2*sigma);
            timer=(retreat>.07&&opening)?timer+dt:0.;
            if((timer>=.06&&saved_z-enc[2]>.09)||retreat>=.19){
                // Stop wiping. Let the taper's reaction centre the body and
                // inspect a new bearing surface only if it is actually below this one.
                phase=Follow;timer=0.;since=obs.t;angle_stopped=theta;
                v[0]=v[1]=0.;
            }else{
                const double delta=.82*a.xy_rate*dt/std::hypot(b,r);
                theta+=delta;
                v[0]=(origin_x+b*theta*std::cos(theta)-cmd[0])/dt;
                v[1]=(origin_y+b*theta*std::sin(theta)-cmd[1])/dt;
                // A slow one-sided datum follower tracks drift above the face.
                if(obs.mean[2]>.75*guiding&&q[2]>z0){z0=q[2];saved_z=enc[2];}
            }
        }else if(old==Follow){
            // The descent scale is the chamfer depth, not the depth map error.
            if(z0-q[2]>.40&&saved_z-enc[2]>.29){
                release_z=z0;exit_radius=r;phase=Idle;
            }else if(age>2.25){
                if(z0-q[2]>.18&&obs.mean[2]>.5*guiding){
                    release_z=z0;exit_radius=r;phase=Idle;
                }else{
                    phase=Scan;since=obs.t;timer=0.;
                }
            }
        }
        return nullptr;
    }
};
} // namespace connector
