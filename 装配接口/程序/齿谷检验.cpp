// Test the same production helper with the plug physically separate from all tools.
// A load on spin is an equal and opposite couple on the two parts of the plug.
#include "coupling.hpp"
#include <cstdio>
#include <cmath>
extern "C" int probe(mjModel*m,mjData*d,double ramp,int n,double*result,char*err){
    int j=0;
    using namespace article;
    try{
        if(m->nq!=24||deutsch)throw std::runtime_error("only B4/J599 here");
        const int s=m->nv-1;
        const double q0=d->qpos[m->nq-1],dt=m->opt.timestep;
        for(;j<n;j++){
            const double t=j*dt;
            const double tau=ramp*std::max(0.,t-.0125);
            d->qfrc_applied[s]=1.e6*tau;
            mj_step1(m,d);coupling::Inside test;
            test.add(m,d);
            if(test.start!=0)throw std::runtime_error("external contacts present");
            const double increment=d->qfrc_applied[s]-1.e6*tau;
            test.solve(m,d);
            if(d->qfrc_applied[s]!=1.e6*tau || m->dof_frictionloss[s]!=0.)
                throw std::runtime_error("unrestored input");
            if(mj_name2id(m,mjOBJ_TENDON,"j599_face_phase")>=0 &&
               m->tendon_frictionloss[mj_name2id(m,mjOBJ_TENDON,"j599_face_phase")]!=0.)
                throw std::runtime_error("unrestored cap");
            double carry=0.;
            for(int k=test.thrust;k<test.end;k++){
                double a[6]{};mj_contactForce(m,d,k,a);carry+=.001*a[0];
            }
            result[0]=d->time;result[1]=d->qpos[m->nq-2];
            result[2]=d->qpos[m->nq-1]-q0;result[3]=d->qvel[s];result[4]=tau;
            result[5]=(d->qfrc_constraint[s]+increment)*1.e-6;
            result[6]=carry;result[7]=test.face_sliding_moment(d)*.001;
            result+=8;
            if(ramp!=0. && std::abs(d->qpos[m->nq-1]-q0)>.05*base_per_radian){j++;break;}
        }
    }catch(const std::exception&e){std::snprintf(err,256,"%s",e.what());}
    return j;
}
