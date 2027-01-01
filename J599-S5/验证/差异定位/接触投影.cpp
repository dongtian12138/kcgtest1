// Post-processing only. No MuJoCo state, dynamics, contact force solver, or
// commanded trajectory. Rebuild the exact per-row locations and pressures
// from a recorded pose. Project an independently reconstructed velocity.
#include "insert_load.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <exception>
#include <memory>
using namespace research;
extern "C" int project(int rows,const double *in,double *out,double hz,char *err) {
    try {
        auto p=std::make_unique<bearing::Profile>();
        auto pack=std::make_unique<bearing::Pack>();
        for(int i=0;i<rows;i++,in+=18,out+=24) {
            Pose b;
            b.p=v3(in);
            std::copy_n(in+3,9,b.r.begin());
            const V3 velocity=v3(in+12),spin=v3(in+15);
            pack->reset();
            p->contacts(b,*pack);
            pack->submit([&](bearing::Source s,V3 point,V3 n,double gap,double k,
                             double, std::array<uint64_t,2>){
                const bool clip=(s==bearing::CLIP);
                if(!clip && s!=bearing::BAND) return;
                const V3 r=minus(point,b.p);
                const V3 spinVelocity=cross(spin,r);
                const double mu=clip?article::shaft_mu:article::band_mu;
                const double weight=clip?std::max(1.,k/(1000.*article::jaw_k)):1.;
                const double F=-.001*k*gap;
                const double c=n[2],b2=1.-c*c;
                double *a=out+(clip?12:0);
                a[0]+=F*std::sqrt(b2);
                a[1]+=1.;
                auto evaluate=[&](V3 v,bool actual=false) {
                    const V3 vt=minus(v,scale(bearing::dot(v,n),n));
                    const double speed=mju_norm3(vt.data());
                    const double den=speed+mu*c*vt[2]/b2;
                    const double gamma=den==0.?hz*weight:std::min(hz*weight,mu*F/den);
                    const double normal=F-gamma*c*vt[2]/b2;
                    const double fz=c*normal-gamma*vt[2];
                    if(actual) {
                        a[7]+=F*speed;
                        a[8]+=F*std::abs(vt[2]);
                        a[9]+=gamma*speed*speed;
                        a[10]+=F*(gamma==hz*weight);
                        a[11]+=F;
                    }
                    return fz;
                };
                a[2]+=evaluate(plus(velocity,spinVelocity),true);
                a[3]+=evaluate({0.,0.,velocity[2]});
                a[4]+=evaluate(velocity);
                a[5]+=evaluate(plus({0.,0.,velocity[2]},spinVelocity));
                a[6]+=evaluate(plus(velocity,cross({0.,0.,spin[2]},r)));
            });
        }
        return 0;
    } catch(const std::exception& e) {
        std::snprintf(err,512,"%s",e.what());
        return 1;
    }
}
