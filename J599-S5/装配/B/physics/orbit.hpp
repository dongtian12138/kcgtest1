// Earth-centered gravity in a local orbital frame. Lengths/motion SI except
// that MuJoCo receives kg mm s forces and moments. No control inputs.
#pragma once
#include "robot.hpp"
#include <cmath>
#include <algorithm>
#include <stdexcept>
namespace station_frame {
using namespace research;
constexpr double earth=6378137.,height=400000.,GM=3.986004418e14,radius=earth+height;
constexpr double g0=9.80665,ug=g0*1.e-6,absolute=GM/(radius*radius),n2=absolute/radius;
constexpr double rate=.0011313666536110223;
static_assert(rate*rate/n2>.999999999999&&rate*rate/n2<1.000000000001);
constexpr V3 axis{0.,rate,0.}; // x prograde, y orbit normal, z outward
struct Field {
    V3 base{},vibration{};
    // The common orbital acceleration has already been removed. Add a
    // specified residual drag and a synthetic, not telemetered, disturbance.
    explicit Field(double t=0.){
        const double tau=6.2831853071795864769;
        const double first=3.138*std::sqrt(2.);
        const double next=std::sqrt(.5*(40.*40.-3.138*3.138));
        vibration={ug*next*std::sin(tau*.25*t+.53),
            ug*next*(std::sin(tau*.87*t+1.08)+std::sin(tau*1.65*t+2.17)),
            ug*(first*std::sin(tau*.10*t)+next*std::sin(tau*1.30*t+.92))};
        // Platform acceleration relative to its freely falling origin.
        base=plus({-.5*ug,0.,0.},vibration);
    }
    V3 gravity(V3 x)const{
        // Exact central field g(R+x) - g(R) without subtracting two large
        // accelerations. Use series-free rationalization only.
        const double e=2.*x[2]/radius+mju_dot3(x.data(),x.data())/(radius*radius);
        const double s=std::sqrt(1.+e),inv=1./(s*(1.+e));
        const double minus_one=-e*(s+1./(s+1.))*inv;
        auto a=scale(-n2*inv,x);
        a[2]-=absolute*minus_one;
        return a;
    }
    static V3 centrifugal(V3 x){return {n2*x[0],0.,n2*x[2]};}
    static V3 coriolis(V3 v){return {-2.*rate*v[2],0.,2.*rate*v[0]};}
    V3 at(V3 x,V3 v)const{
        return minus(plus(plus(gravity(x),centrifugal(x)),coriolis(v)),base);
    }
    V3 moment(const R3& I,V3 spin)const{
        // Leading gravity gradient torque and transport of angular momentum:
        // H = I (omega_rel + Omega). I and spin in the rotating coordinates.
        const V3 iz{I[2],I[5],I[8]},iOmega{rate*I[1],rate*I[4],rate*I[7]};
        const auto tide=scale(3.*n2,cross({0.,0.,1.},iz));
        const auto correction=minus(plus(cross(spin,iOmega),cross(axis,plus(map3(I,spin),iOmega))),
                                     map3(I,cross(spin,axis)));
        return minus(tide,correction);
    }
    void apply(const mjModel* m,mjData* d,int plug,int ring,double* y,FILE* log)const{
        // All unprescribed bodies, including the moving links and nut, use
        // COM velocities in this frame. Recompute at the pre-step pose.
        mj_comPos(m,d);mj_comVel(m,d);
        double record[42]={d->time,d->time*rate,absolute,rate};
        std::copy_n(vibration.data(),3,record+4);std::copy_n(base.data(),3,record+7);
        int count=0;
        for(int k=1;k<m->nbody;++k){
            if(!m->body_weldid[k]||m->body_mass[k]<=0.)continue;
            double q[6];mj_objectVelocity(m,d,mjOBJ_BODY,k,q,0);
            const auto x=scale(.001,v3(d->xipos+3*k)),v=scale(.001,v3(q+3));
            const auto a=at(x,v);++count;
            R3 U;std::copy_n(d->ximat+9*k,9,U.begin());
            R3 D=U;
            for(int j=0;j<9;j++)D[j]*=m->body_inertia[3*k+j%3];
            auto I=mm(D,transpose(U));const auto torque=moment(I,v3(q));
            auto f=d->xfrc_applied+6*k;
            if(k!=plug)std::fill_n(f,6,0.);
            for(int j=0;j<3;j++){
                f[j]+=1000.*m->body_mass[k]*a[j];f[3+j]+=torque[j];
            }
            y[93]=std::max(y[93],mju_norm3(a.data()));
            if(k==plug){
                int off=10;
                for(auto u:{x,v,gravity(x),centrifugal(x),coriolis(v),a,torque}){
                    std::copy_n(u.data(),3,record+off);off+=3;
                }
                y[94]=std::max(y[94],mju_norm3(a.data()));
            }
            if(k==ring)std::copy_n(a.data(),3,record+31);
        }
        record[34]=count;record[35]=y[93];record[36]=y[94];
        record[37]=y[95];record[38]=y[92];
        record[39]=m->body_mass[plug];record[40]=m->body_mass[ring];record[41]=m->opt.timestep;
        if(log && int(std::floor(d->time*240.+1.e-5))>=int(y[92])){
            if(std::fwrite(record,sizeof(record),1,log)!=1)throw std::runtime_error("orbital ledger");
            ++y[92];
        }
    }
};
} // namespace station_frame
