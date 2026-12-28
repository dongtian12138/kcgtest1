// Controller-only state. No physics headers, workpiece state, contact labels, or case metadata.
// Encoder units here: mm outward and radians, effort units: N and N mm.
#pragma once
#include <array>
#include <cmath>
#include <algorithm>
#include <stdexcept>
#include "feed_model.hpp"
#include "backoff.hpp"
namespace across {
inline constexpr double to_deg=180./3.14159265358979323846;
inline constexpr double lead=7.62/360., tooth=360./96.;
struct Packet {
    double z=0.,roll=0.,force=0.,moment=0.; // roll in the wrist convention, moment in N m
    template<class Six> static Packet from(const Six& q,const Six& f){
        return {q[2],q[5]*to_deg,f[2],f[5]*.001};
    }
};
template<size_t N>
inline double affine(const double(&b)[N],const std::array<double,N-1>& x){
    double y=b[0];for(size_t i=0;i<N-1;++i)y+=b[i+1]*x[i];return y;
}
struct TurnSummary {
    int n=0;
    Packet first{},last{};
    double force=0.,moment=0.,f2=0.,m2=0.,work=0.;
    void sample(const Packet& p){
        if(!n)first=p;
        else work+=.5*(last.moment+p.moment)*(last.roll-p.roll);
        ++n;last=p;
        const double df=p.force-force,dm=p.moment-moment;
        force+=df/n;moment+=dm/n;
        f2+=df*(p.force-force);m2+=dm*(p.moment-moment);
    }
    double wrist()const{return first.roll-last.roll;}
    double feed()const{return first.z-last.z;}
    double forward_estimate()const{
        if(n<2)return 0.;
        double w=wrist(),z=feed();
        if(w<=0.)return 0.;
        // Finite travel, deformation at the two endpoints, and load accumulated over the arc.
        double correction=affine(feed_model::turn,{w,z,std::max(-z,0.),w*force,w*std::sqrt(std::max(0.,f2/n)),
            w*moment,w*std::sqrt(std::max(0.,m2/n)),last.moment-first.moment,last.force-first.force});
        return std::clamp(w+correction,0.,w);
    }
    double forward_width()const{
        return std::min(feed_model::turn_sigma,std::abs(wrist()));
    }
    bool unresolved_motion()const{return forward_estimate()-forward_width()>tooth;}
};
struct Feed {
    // The state is carried even through a complete release. Only the relative hand
    // transform is re-established at a new grip. Units are degrees and degrees squared.
    double mean=0.,var=0.,anchor=0.,span=0.,elastic=0.;
    // Keep an angular odometer and a separate height ledger (in equivalent degrees).
    double path=0.,path_var=0.;
    double last_angle=0.,last_sd=0.,probe_radius=0.;
    Packet at_stop{};
    bool pending=false,forward=true;
    double spread()const{return std::sqrt(std::max(0.,var));}
    double path_sd()const{return std::sqrt(std::max(0.,path_var));}
    double lower()const{return lead*(path-path_sd());}
    double center(double turn)const{return std::clamp(lead*(anchor+turn),0.,span);}
    double prediction(double turn,double cap)const{
        // Unwind is not credited as insertion. Preserve the existing axial compliance budget.
        return std::clamp(lead*(anchor+turn),0.,cap);
    }
    void correct(){
        // An unresolved change smaller than either the uncertainty or one encoder bin
        // cannot justify repositioning. A correction cannot use more than the compliant travel.
        if(std::abs(path-anchor)>std::max(path_sd(),.1/lead))
            anchor+=std::clamp(path-anchor,-elastic/lead,elastic/lead);
        anchor=std::max(0.,anchor);
    }
    void close_turn(const TurnSummary& inputs,double command,bool nominal_count,
                    double cap,double allowance,double probe_wrist,const rewind_sense::Estimate& reverse){
        if(inputs.n<2)throw std::runtime_error("not enough observations in turn");
        span=cap;elastic=allowance;forward=command>=0.;
        last_angle=forward?inputs.forward_estimate():reverse.angle;last_sd=forward?inputs.forward_width():reverse.unc;
        // The active roll test is out of calibration. No assumption of full
        // transmission during that submotion: add its midpoint with half-width.
        probe_radius=.5*std::max(0.,probe_wrist);
        mean+=last_angle+probe_radius;
        var+=last_sd*last_sd+probe_radius*probe_radius;
        if(forward){
            path+=last_angle+probe_radius;
            path_var+=last_sd*last_sd+probe_radius*probe_radius;
        }else{
            path+=reverse.z/lead;
            path_var+=(reverse.zu/lead)*(reverse.zu/lead);
        }
        if(nominal_count)anchor+=command;
        at_stop=inputs.last;pending=true;correct();
    }
    double coast(Packet settled){
        // Read at the end of the ordinary clamped post-turn wait. This estimates
        // the full inter-grip increment; unrestricted motion while open is not sensed.
        if(!pending)throw std::runtime_error("unpaired regrasp");
        const double w=at_stop.roll-settled.roll;
        const double x=affine(feed_model::gap,{w,w*at_stop.moment,w*settled.moment,w*at_stop.force,w*settled.force});
        const double angle=forward?std::clamp(x,std::min(0.,w),std::max(0.,w)):0.;
        const double sd=forward?feed_model::gap_sigma:std::hypot(feed_model::gap_sigma,w);
        pending=false;mean+=angle;var+=sd*sd;path+=angle;path_var+=sd*sd;correct();return angle;
    }
};
}
