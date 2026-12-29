// Independent 3-DOF forward solve, with MuJoCo's ORIGINAL mj_constraintUpdate
// and unmodified normal/tangent law. Bracket the directional derivative
// directly; do not expand the norm squared at a candidate step size.
#pragma once
#include <mujoco/mujoco.h>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <algorithm>
#include <array>
namespace fixture_check {
using A=std::array<double,3>;
using B=std::array<double,9>;
thread_local int max_iter=0;
thread_local long steps=0,niter=0;
thread_local double worst_f=0.,worst_t=0.;
void equilibrium(mjModel* m,mjData* d){
    if(m->nv!=3 || mj_isSparse(m) || d->nefc>3*1500)throw std::runtime_error("dense fixture only");
    mj_fwdActuation(m,d);
    mj_fwdAcceleration(m,d);
    double e[4500];
    B mass{};
    mj_fullM(m,mass.data(),d->qM);
    auto residual=[&](const A& a,bool hessian){
        mj_mulJacVec(m,d,e,a.data());
        mju_subFrom(e,d->efc_aref,d->nefc);
        mj_constraintUpdate(m,d,e,nullptr,int(hessian));
        A r{};
        mju_mulMatVec3(r.data(),mass.data(),a.data());
        for(int k=0;k<3;k++)r[k]-=d->qfrc_smooth[k]+d->qfrc_constraint[k];
        return r;
    };
    auto curvature=[&](){
        B H=mass;
        for(int j=0;j<d->nefc;j++){
            const double* u=d->efc_J+3*j;
            const int state=d->efc_state[j];
            if(state==mjCNSTRSTATE_SATISFIED)continue;
            if(state==mjCNSTRSTATE_CONE){
                const mjContact& c=d->contact[d->efc_id[j]];
                if(c.efc_address!=j||c.dim!=3)throw std::runtime_error("unexpected contact dimension");
                double tmp[9];mju_mulMatMat(tmp,c.H,u,3,3,3);
                for(int k=0;k<3;k++)for(int l=0;l<3;l++)for(int i=0;i<3;i++)
                    H[k*3+l]+=u[3*i+k]*tmp[3*i+l];
                j+=2;
            }else if(state==mjCNSTRSTATE_QUADRATIC){
                for(int k=0;k<3;k++)for(int l=0;l<3;l++)H[3*k+l]+=u[k]*d->efc_D[j]*u[l];
            }else throw std::runtime_error("unknown fixture constraint");
        }
        return H;
    };
    A x={d->qacc_warmstart[0],d->qacc_warmstart[1],d->qacc_warmstart[2]};
    for(int loop=0;;loop++){
        A r=residual(x,true);
        double ef=std::max(std::abs(r[0]),std::abs(r[1]))*.001,et=std::abs(r[2])*1.e-6;
        if(ef<1.e-6 && et<1.e-8){
            worst_f=std::max(worst_f,ef);worst_t=std::max(worst_t,et);
            max_iter=std::max(max_iter,loop);steps++;niter+=loop;
            break;
        }
        if(loop>=60){
            std::fprintf(stderr,"stationarity failed t %.9g F %.9g T %.9g\n",d->time,ef,et);
            throw std::runtime_error("failed physical equilibrium check");
        }
        B H=curvature();
        if(mju_cholFactor(H.data(),3,1.e-14)!=3)throw std::runtime_error("Hessian not SPD");
        A dir{};mju_cholSolve(dir.data(),H.data(),r.data(),3);
        auto point=[&](double t){return A{x[0]-t*dir[0],x[1]-t*dir[1],x[2]-t*dir[2]};};
        auto deriv=[&](double t){auto y=residual(point(t),false);return -mju_dot3(y.data(),dir.data());};
        double lo=0.,hi=1.,s0=-mju_dot3(r.data(),dir.data()),s1=deriv(hi);
        if(s1<=-.15*s0){x=point(1.);continue;}
        // Monotone derivative, bisection prevents loss of significance at a cone tip.
        for(int k=0;k<25;k++){
            double mid=(lo+hi)*.5;
            double z=deriv(mid);
            if(std::abs(z)<-.035*s0){lo=hi=mid;break;}
            if(z>0)hi=mid;else lo=mid;
        }
        x=point((lo+hi)*.5);
    }
    mju_copy(d->qacc,x.data(),3);
    mju_copy(d->qacc_warmstart,x.data(),3);
    mj_implicit(m,d);
}
}
