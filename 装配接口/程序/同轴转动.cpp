// Bench only. Use 8 or 3 active coordinates and the B4 solver functions.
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
    void advance(double*o,double target,double k,double damp){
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
        solve();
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
