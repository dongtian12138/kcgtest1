// Isolated simulation of an external transducer. Read at the wrist, in wrist axes.
// Surface normals, fixture angle, actual plug pose and contact truth are unavailable here.
#pragma once
namespace held {
struct Digitizer {
    Vec codes{}, digital{};
    std::mt19937_64 rng;
    std::normal_distribution<double> normal;
    const Trial& t;
    double applied=0., max_change=0.;
    explicit Digitizer(const Trial& a):rng(a.seed^0xe68983da74420dULL),t(a){}
    int age_steps()const{return int(std::ceil(1920./t.input_hz))-1;}
    Vec observe(const double* analog,const Servo& arm,int n){
        const int hz=int(t.input_hz);
        if(n==0 || (std::int64_t(n)*hz)/1920!=(std::int64_t(n-1)*hz)/1920){
            for(int j=0;j<6;j++){
                const double sigma=1000.*(j<3?t.white_force:t.white_moment);
                const double step=1000.*(j<3?t.source_force:t.source_moment);
                codes[j]=quant(analog[j]+(sigma>0.?sigma*normal(rng):0.),step);
            }
        }
        // Same estimated gravity correction and reference frame as before.
        digital=arm.load(codes.data(),t);
        if(!t.application)return digital;
        // A lateral reaction at the tip creates a long moment arm at the wrist.
        // Allocate part of the residual bending to force error. This estimate
        // assumes a small tip couple; test against off-axis and blocked contacts.
        const V3 lever=map3(transpose(arm.home.r),minus(arm.absolute.p,arm.wrist.p));
        const double square=mju_dot3(lever.data(),lever.data());
        if(!(square>1.))throw std::runtime_error("invalid wrist lever");
        V3 moment=v3(digital.data()+3);
        V3 adjust=scale(-1./square,cross(lever,moment));
        if(t.application==2.){
            // Bound the allocation by half a *source* force bin per wrist axis.
            // This bounds the correction only, not total sensor error.
            const auto R=mm(transpose(arm.home.r),arm.wrist.r);
            auto delta=map3(transpose(R),adjust);
            for(auto& f:delta)f=connector::clip(f,.5*t.source_force);
            adjust=map3(R,delta);
        }
        auto length=mju_norm3(adjust.data());
        applied+=length;max_change=max(max_change,length);
        const auto residual=minus(moment,cross(lever,adjust));
        Vec out=digital;
        for(int j=0;j<3;j++){
            out[j]+=adjust[j];out[j+3]=residual[j];
        }
        return out;
    }
};
} // namespace held
