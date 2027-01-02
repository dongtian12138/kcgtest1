// Measured jacket bearing in the initial bare hand. Zero yaw is the
// bisector of the two adjacent fingers. The shift is executed only open.
#pragma once
namespace mating {
struct ClearanceTurn {
    bool valid=false;
    double center=0.;
    Vec offset{},incline{};
    explicit ClearanceTurn(const double* plan){
        valid=plan[0]>0.;center=plan[1];
        offset[0]=plan[2];offset[1]=plan[3];
        offset[3]=plan[4];offset[4]=plan[5];
        incline[3]=plan[6];incline[4]=plan[7];
    }
    Vec command(Vec nominal,double gain)const{
        if(gain<=0.)return nominal;
        // Re-reference a circular grip to the empty hand after releasing
        // the shell. Only known transforms estimated at pickup are used.
        Vec t{};
        for(int k=0;k<5;k++){
            nominal[k]+=gain*incline[k];
            t[k]=gain*offset[k];
        }
        const auto pose=Pose::from(nominal)*Pose::from(t);
        auto v=pose.values();
        v[5]+=2.*M_PI*std::nearbyint((nominal[5]-v[5])/(2.*M_PI));
        return v;
    }
};
}
