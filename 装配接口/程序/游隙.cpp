#include "coupling.hpp"
#include <cstring>
extern "C" int settle(mjModel*m,mjData*d,int count,double*result,char*err){
    int j=0;
    try{
        for(;j<count;j++){
            auto q=d->qpos+m->nq-2;auto v=d->qvel+m->nv-2;
            result[0]=d->time;result[1]=q[0];result[2]=q[1];result[3]=v[0];result[4]=v[1];
            const double prior=d->qfrc_applied[m->nv-1];
            mj_step1(m,d);coupling::Inside test;test.add(m,d);
            const double bias=d->qfrc_applied[m->nv-1]-prior;
            test.solve(m,d);
            result[5]=0.;result[6]=0.;result[7]=0.;result[8]=0.;
            for(int k=test.start;k<test.end;k++){
                double u[6]{};mj_contactForce(m,d,k,u);
                result[k<test.thrust?5:6]+=.001*u[0];
                if(k<test.thrust)result[7]+=.001*test.target(d,k);
            }
            result[8]=(d->qfrc_constraint[m->nv-1]+bias)*.001;
            result+=9;
        }
    }catch(const std::exception&e){std::snprintf(err,256,"%s",e.what());}
    return j;
}
