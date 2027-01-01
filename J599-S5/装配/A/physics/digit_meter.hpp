// Optional passive measurement on every integrated step. No state flows back to the controller.
// Each stage writes its own file. Per-step normal sums and the norm of the resultant are distinct.
#pragma once
#include <mujoco/mujoco.h>
#include <cstdio>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <algorithm>
namespace j35meter{
struct Output{
    std::FILE* f=nullptr;
    const char* directory=std::getenv("J35_LOG");
    void sample(const mjModel*m,const mjData*d,const int*ids,int tool,int ring,int shell,int stage){
        if(!directory || !*directory)return;
        if(!f){
            std::string path=std::string(directory)+"/"+std::to_string(stage)+".f64";
            f=std::fopen(path.c_str(),"wbx");
            if(!f)throw std::runtime_error("new measurement directory needed");
        }
        double a[22]{d->time,m->opt.timestep,d->qpos[m->nq-2],d->qpos[m->nq-1]};
        double net[3][3]{};
        const double*centre=d->xpos+3*ring;
        const auto*R=d->xmat+9*ring;double axis[3]{R[2],R[5],R[8]};
        for(int k=0;k<d->ncon;k++){
            auto& c=d->contact[k];
            const int x=c.geom[0],y=c.geom[1];if(x<0||y<0)continue;
            if(x>=m->ngeom||y>=m->ngeom)throw std::runtime_error("invalid digit contact id");
            int u=ids[x],v=ids[y];if((u>=0)==(v>=0))continue;
            int who=u<0?v:u;
            if(who<0||who>=3)throw std::runtime_error("invalid digit group");
            const int obj=m->geom_bodyid[u<0?x:y];
            if(obj!=tool&&obj!=ring&&obj!=shell)continue;
            double w[6]{};mj_contactForce(m,d,k,w);
            if(w[0]<=0.)continue;
            double* q=a+4+6*who;
            const double fn=.001*w[0];
            if(obj==shell){q[5]+=fn;continue;}
            q[0]+=fn;if(obj==ring)q[1]+=fn;
            q[2]=std::max(q[2],fn);
            double F[3],torque[3],lever[3],M[3];
            mju_mulMatTVec3(F,c.frame,w);mju_mulMatTVec3(torque,c.frame,w+3);
            // MuJoCo stores the wrench applied to geom2. Report the load on the connector.
            double sg=u>=0?.001:-.001;
            for(int i=0;i<3;i++)net[who][i]+=sg*F[i];
            if(obj==ring){
                mju_sub3(lever,c.pos,centre);mju_cross(M,lever,F);mju_addTo3(M,torque);
                q[4]+=sg*mju_dot3(M,axis);
            }
        }
        for(int i=0;i<3;i++)a[4+6*i+3]=mju_norm3(net[i]);
        if(std::fwrite(a,sizeof(double),22,f)!=22)throw std::runtime_error("digit sampling storage");
    }
    ~Output(){if(f)std::fclose(f);}
};
inline void sample(const mjModel*m,const mjData*d,const int*ids,int tool,int ring,int shell,int stage){
    static thread_local Output out[3];out[stage].sample(m,d,ids,tool,ring,shell,stage);
}
}
