// Read-only online supervisor after permission to release. The connector is
// no longer on the force sensor's load path. Confirm only that the tool cleared,
// never infer post-release clamp load from a zero wrist signal.
#pragma once
#include "retention.hpp"
namespace across {
struct Departure {
    bool opening=false;
    double start_z=0.,travel=0.,least=1e6,max_gap=0.;
    seat_proof::Window steady{};
    void begin(double z,double escape){
        if(!opening){start_z=z;travel=escape;opening=true;}
    }
    void observe(Packet p,const std::array<double,3>& q,const std::array<double,3>& digit,const Bearing& b){
        if(!opening)return;
        least=std::min(least,p.z-start_z);
        for(int k=0;k<3;k++)max_gap=std::max(max_gap,std::abs(q[k]-digit[k]));
        steady.sample(p.force-b.ref_f,p.moment-b.ref_m,p.z,p.roll);
    }
    bool clear(const Bearing& b)const{
        return opening && steady.n==720 && travel>0. && least>=travel-.1 && max_gap<=.002 &&
               std::abs(steady.force)<=3.*b.sf && std::abs(steady.torque)<=3.*b.sm;
    }
    void save(const char* name,const Bearing& b)const{
        std::ofstream s(std::string(name)+".departure");
        s.exceptions(std::ios::badbit|std::ios::failbit);
        s<<"observed,packets,withdrawal_mm,min_motion_mm,max_digit_error_rad,free_residual_N,free_residual_Nm,band_N,band_Nm\n"
         <<std::setprecision(16)<<(clear(b)?"CLEAR":"UNCONFIRMED")<<','<<steady.n<<','<<travel<<','<<least<<','<<max_gap
         <<','<<steady.force<<','<<steady.torque<<','<<3.*b.sf<<','<<3.*b.sm<<'\n';
    }
};
}
