// Bench only. Use 8 or 3 active coordinates and the model-specific contact functions.
// No controller, axial feed, tooth tracking rule or reference sleeve angle.
#include "plant.hpp"
#include <memory>
#include <cstdio>
namespace mating {
struct Bench {
    mjModel*m; mjData*d;
    struct {double dt;} sys;
    // Declaration block, force construction, solver, thread and stop from the run.
#include "production.inc"
    Bench(mjModel*model,mjData*data,const char*name):m(model),d(data){
        if(!((m->nq==3&&m->nv==3)||(m->nq==9&&m->nv==8))||m->nu)throw std::runtime_error("bench coordinates");
        sys.dt=m->opt.timestep;
        mesh.init(name);mesh.timed=true;
        shell_id=mj_name2id(m,mjOBJ_GEOM,"wall0");
        plug_id=mj_name2id(m,mjOBJ_GEOM,"pilot");
        ring_id=mj_name2id(m,mjOBJ_GEOM,"nut_bound");
        if(std::min({shell_id,plug_id,ring_id})<0)throw std::runtime_error("missing bodies");
        insert=(1<<int(bearing::COUNT))-1;
        sock=Pose{R3{1.,0.,0.,0.,1.,0.,0.,0.,1.},V3{}};
        socket_inv=sock.inverse();
    }
    void advance(double*o,double target,double k,double damp,const double*external=nullptr){
        const int nq=m->nq,nv=m->nv;
        const bool axial=nq==3;
        auto core_yaw=[&](){
            if(axial)return 0.;
            double R[9];mju_quat2Mat(R,d->qpos+3);
            return std::atan2(-R[1],R[0]);
        };
        auto heading=[&](){return d->qpos[nq-1]-core_yaw();};
        auto speed=[&](){return d->qvel[nv-1]-(axial?0.:d->qvel[5]);};
        double tau=k*(target-heading())-damp*speed();
        // A pure external couple on the ring about its real axis. The free
        // joint uses body angular velocities. Positive spin is around -core Z.
        d->qfrc_applied[nv-1]=tau*1000000.;
        if(!axial)d->qfrc_applied[5]=-tau*1000000.;
        if(external){
            // Axial load at the sleeve joint origin. The screw motion is
            // entirely determined by constraints, not by the fixture input.
            const double F=external[1],dash=external[6];
            double a[3]={0.,0.,1.};
            if(!axial){double R[9];mju_quat2Mat(R,d->qpos+3);a[0]=R[2];a[1]=R[5];a[2]=R[8];}
            const double vbody=axial?d->qvel[0]:mju_dot3(a,d->qvel);
            const double f=F-dash*(d->qvel[nv-2]-vbody);
            if(axial)d->qfrc_applied[0]=-1000.*(external[0]+f);
            else for(int i=0;i<3;i++)d->qfrc_applied[i]=-1000.*(external[0]+f)*a[i];
            d->qfrc_applied[nv-2]=1000.*f;
            if(external[2]!=0.)throw std::runtime_error("couple input must use handle");
        }
        mj_step1(m,d);
        body=Pose::body(d,m->geom_bodyid[plug_id]);
        ring=Pose::body(d,m->geom_bodyid[ring_id]);
        first=d->ncon;
        for(int i=0;i<first;i++){
            const auto&g=d->contact[i].geom;
            if(m->geom_bodyid[g[0]]!=m->geom_bodyid[shell_id]&&m->geom_bodyid[g[1]]!=m->geom_bodyid[shell_id])
                throw std::runtime_error("unexpected fixture contact");
            kind[i]=GUIDE;
        }
        inside.add(m,d);
        for(int i=inside.start;i<inside.thrust;i++)kind[i]=int(PAWL);
        for(int i=inside.thrust;i<inside.end;i++)kind[i]=int(THRUST);
        contact();
        detail(socket_inv*body);
#ifdef J35_L_SOURCE
        solve(false);
#else
        solve();
#endif
        if(d->qfrc_applied[nv-1]!=tau*1.e6)throw std::runtime_error("unrestored torque");
        for(int i=0;i<mjNWARNING;i++)if(d->warning[i].number)throw std::runtime_error("MuJoCo warning");
        if(interface.outside_leaf || interface.outside_shield || interface.wrong_hole)
            throw std::runtime_error("insert profile range");
        double forces[GROUPS]{};
        for(int i=0;i<d->ncon;i++){
            double f[6]{};mj_contactForce(m,d,i,f);
            forces[kind[i]]+=.001*f[0];
        }
        o[0]=d->time;o[1]=-d->qpos[axial?0:2];o[2]=article::half-d->qpos[nq-2];o[3]=heading();
        o[4]=speed();o[5]=tau;o[6]=forces[THREAD];o[7]=forces[STOP];o[8]=pack.wet;
        o[9]=mesh.min_d;o[10]=nthread;o[11]=forces[PAWL];o[12]=forces[THRUST];
        o[13]=forces[SEAL];o[14]=forces[CLIP];o[15]=forces[BAND];
        o[16]=core_yaw();o[17]=axial?0.:std::hypot(d->qpos[0],d->qpos[1]);
        o[18]=axial?0.:2.*std::asin(std::hypot(d->qpos[4],d->qpos[5]));
        o[19]=forces[GUIDE];o[20]=d->qpos[nq-1];
        if(external){
            o[21]=mesh.cross.active;o[22]=mesh.cross.filled;o[23]=nsheet;
            o[24]=mesh.cross.covered;o[25]=mesh.cross.projected;
            o[26]=d->qfrc_applied[nv-2]*.001;o[27]=forces[BORE];
#ifdef J35_RESOLVE_METAL
            o[28]=last_iterations;o[29]=last_miss_N;
            if(inside.end<elastic_start){
                std::vector<double> observed_velocity(d->nefc);
                mj_mulJacVec(m,d,observed_velocity.data(),d->qvel);
                std::vector<double> aJ(d->nefc);
                mj_mulJacVec(m,d,aJ.data(),d->qacc);
                for(int u=0;u<std::min(int(mjNISLAND),std::max(int(d->nisland),1));++u)
                    o[36]=std::max(o[36],double(d->solver_niter[u]));
                const double dt=sys.dt;
#ifdef J35_SHARED_SHELL
                const double shared=axial_resultant_N()/shell_rate;
#endif
                for(int i=inside.end;i<elastic_start;i++){
                    const auto& c=d->contact[i];
                    const int j=c.efc_address;const auto *v=observed_velocity.data()+j;
                    const auto *lambda=d->efc_force+j;
                    const bool thread=kind[i]==THREAD;
                    if(j<0||(!thread&&kind[i]!=STOP))throw std::runtime_error("invalid witness");
#ifdef J35_SHARED_SHELL
                    const double L=thread?12.:32.,K=thread?1000.*turn_rate:1.5e8;
                    const double offset=beta[i]*shared;
#else
                    const double L=thread?12.:32.,K=thread?8.e7:1.5e8;
#endif
                    const double mass=m->body_mass[m->geom_bodyid[thread?ring_id:plug_id]];
                    const double C=.7*std::sqrt(K*mass),gap=c.dist+dt*v[0];
#ifdef J35_SHARED_SHELL
                    const double expect=max(0.,-K*(gap+offset)-C*(v[0]+max(0.,c.dist)/dt))*.001/L;
#else
                    const double expect=max(0.,-K*gap-C*(v[0]+max(0.,c.dist)/dt))*.001/L;
#endif
                    const double f=lambda[0]*.001;
                    if(f< -1.e-8)throw std::runtime_error("negative pressure");
                    o[30]+=std::abs(f-expect);
                    const double vp=d->efc_vel[j]+dt*aJ[j];
                    const double gp=c.dist+dt*vp;
#ifdef J35_SHARED_SHELL
                    const double accp=max(0.,-K*(gp+offset)-C*(vp+max(0.,c.dist)/dt))*.001/L;
#else
                    const double accp=max(0.,-K*gp-C*(vp+max(0.,c.dist)/dt))*.001/L;
#endif
                    o[37]+=std::abs(f-accp);
                    o[38]+=std::abs(accp-expect);
                    o[39]=max(o[39],std::abs(vp-v[0]));
                    if(gap>0.&&f>1.e-8){o[31]+=f;o[32]=max(o[32],gap);}
                    if(c.dim==3){
                        const double norm=std::hypot(lambda[1],lambda[2])*.001;
                        o[33]=max(o[33],norm-f*c.friction[0]);
                        const double work=(lambda[1]*v[1]+lambda[2]*v[2])*1.e-6*dt;
                        o[34]+=work; o[35]+=max(0.,work);
                    }
                }
            }
#endif
        }
    }
};
}
extern "C" int operate(mjModel*m,mjData*d,const char*path,int n,const double*command,double*out,char*err){
    int i=0;
    try{
        auto t=std::make_unique<mating::Bench>(m,d,path);
        for(;i<n;i++,out+=21,command+=3)t->advance(out,command[0],command[1],command[2]);
    }catch(const std::exception&e){std::snprintf(err,256,"%s",e.what());}
    return i;
}
extern "C" int full_turn(mjModel*m,mjData*d,const char*path,int n,const double*command,double*out,char*err){
    int i=0;
    try{
        auto t=std::make_unique<mating::Bench>(m,d,path);
        #ifdef J35_RESOLVE_METAL
        constexpr int stride=40;
#else
        constexpr int stride=28;
#endif
        for(;i<n;i++,out+=stride,command+=7){
            t->advance(out,command[4],.001*command[3],.001*command[5],command);
            if(out[1]<=0. && out[1]-out[2]<=0.){++i;break;}
        }
    }catch(const std::exception&e){std::snprintf(err,256,"%s",e.what());}
    return i;
}
