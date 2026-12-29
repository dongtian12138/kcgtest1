// Coaxial component bench. The fixture fixes lateral and angular alignment.
// Only three coordinates remain: body translation, captive slide, and spin.
// No axial displacement or thread relation is imposed. The loading device
// is a finite torsional spring driven first forward, then in reverse.
#include "contact_copy.hpp"
#include <cstdio>
#include <memory>
#include <array>
namespace mating {
void check(bool test,const char* why){if(!test)throw std::runtime_error(why);}
void initialize(Plant& p,mjModel*m,mjData*d,const char*asset,int mask){
    p.m=m;p.d=d;p.sys.dt=m->opt.timestep;
    p.mesh.init(asset);p.mesh.timed=true;p.insert=mask;
    p.shell_id=mj_name2id(m,mjOBJ_GEOM,"wall0");
    p.ring_id=mj_name2id(m,mjOBJ_GEOM,"nut_bound");
    p.plug_id=mj_name2id(m,mjOBJ_GEOM,"pilot");
    p.sock={angles(0.,0.,0.),{0.,0.,0.}};
    p.socket_inv=p.sock.inverse();
    check(m->nq==3&&m->nv==3&&p.shell_id>=0&&p.ring_id>=0&&p.plug_id>=0,"fixture invalid");
}
void do_step(Plant& p){
    mj_step1(p.m,p.d);
    p.body=Pose::body(p.d,p.m->geom_bodyid[p.plug_id]);
    p.ring=Pose::body(p.d,p.m->geom_bodyid[p.ring_id]);
    p.first=p.d->ncon;
    check(p.first==0,"unplanned contact");
    p.inside.add(p.m,p.d);
    for(int j=p.inside.start;j<p.inside.thrust;j++)p.kind[j]=int(PAWL);
    for(int j=p.inside.thrust;j<p.inside.end;j++)p.kind[j]=int(THRUST);
    p.contact();p.detail(p.socket_inv*p.body);p.solve(false);
}
double smooth(double u){u=std::clamp(u,0.,1.);return u*u*(3.-2.*u);}
}
using namespace mating;
extern "C" int run_pair(mjModel* m,mjData* d,const char* asset,const double* setup,const char* path,char* why){
    std::unique_ptr<FILE,int(*)(FILE*)> file(std::fopen(path,"wb"),std::fclose);
    try{
        check(file.get(),"file error");
        const int hz=int(std::lround(1./m->opt.timestep));
        auto sim=std::make_unique<Plant>();
        auto& p=*sim;
        const double dt=m->opt.timestep;
        const int mask=int(setup[0]);
        const double rate=setup[1]*rad,feed=setup[2],seed=setup[3]*rad;
        const double K=setup[4],c=setup[5],max_torque=setup[6],withdraw=setup[7];
        mj_resetData(m,d);
        initialize(p,m,d,asset,mask);
        d->qpos[0]=-6.4;d->qpos[1]=0.;d->qpos[2]=seed;
        double target=seed,turn=0.,first=-1.,brake=-1.,reverse=-1.,end=-1.;
        double press_duration=0.,fall=0.;
        int phase=0;
        const long limit=long(ceil((4.+2.*600./setup[1])*hz));
        for(long it=0;it<limit;++it){
            const double t=d->time;
            if(phase==0 && t>=.40){phase=1;first=t;}
            if(phase==1 && (press_duration>=.03 || turn>300.*rad)){phase=2;brake=t;}
            if(phase==2 && t-brake>=.25){phase=3;reverse=t;}
            if(phase==3 && (fall>.05 || target<seed-85.*rad)){phase=4;end=t;}
            if(phase==4 && t-end>.04)break;
            const double rate_now=phase==1?rate*smooth((t-first)/.2):phase==3?-rate*smooth((t-reverse)/.2):0.;
            target+=dt*rate_now;
            turn=std::max(turn,target-seed);
            const double q=d->qpos[2],dq=d->qvel[2],z=-d->qpos[0],u=d->qpos[1];
            double push=feed*smooth(t/.2);
            if(phase>=3)push+=( -withdraw-feed)*smooth((t-reverse)/.2);
            // Axial test load is applied to the ring (z_ring = z_body - play).
            d->qfrc_applied[0]=-1000.*push;
            d->qfrc_applied[1]= 1000.*push;
            const double tau=std::clamp(K*(target-q)+c*(rate_now-dq),-max_torque,max_torque);
            d->qfrc_applied[2]=tau*1.e6;
            do_step(p);
            double F[GROUPS]{},Z[GROUPS]{},M[GROUPS]{};
            for(int k=p.first;k<d->ncon;k++){
                const auto& contact=d->contact[k];int g=p.kind[k];
                double w[6],f[3],moment[3];mj_contactForce(m,d,k,w);
                mju_mulMatTVec3(f,contact.frame,w);
                mju_cross(moment,contact.pos,f);
                F[g]+=.001*w[0]; Z[g]+=.001*f[2]; M[g]+=1e-6*moment[2];
            }
            if(!(mask&6))check(F[BORE]==0.&&F[CLIP]==0.,"absent pin contributed");
            double err=std::abs(M[THREAD]+M[PAWL]+M[THRUST]+1.e-6*d->qfrc_constraint[2]);
            press_duration=F[STOP]>0.?press_duration+dt:0.;
            fall=F[THREAD]==0. && z<7.35?fall+dt:0.;
            check(std::abs(d->time-t-dt)<1.e-8,"invalid time increment");
            for(int j=0;j<mjNWARNING;j++)check(!d->warning[j].number,"mujoco warning");
            const double out[]={t,double(phase),target/rad,q/rad,dq/rad,z,u,push,tau,
              M[PAWL],M[THREAD],M[THRUST],F[PAWL],F[THREAD],F[THRUST],F[STOP],F[BAND],F[BORE],F[CLIP],F[SEAL],
              Z[THREAD],Z[THRUST],Z[PAWL],Z[BAND],Z[BORE],Z[CLIP],Z[SEAL],Z[STOP],
              p.mesh.min_d,err,d->qvel[2]/rad};
            check(std::fwrite(out,sizeof(out),1,file.get())==1,"incomplete trace");
            if(it%hz==0)std::printf("%.0f %d %.3f %.3f %.4f %.4f %.4f %.4f %.4f %.3f %.3f\n",
                t,phase,q/rad,target/rad,z,u,tau,M[PAWL],M[THREAD],F[STOP],F[CLIP]);
            if(it%hz==0)std::fflush(stdout);
        }
        using namespace fixture_check;
        std::printf("balance %ld %ld %d %.12g %.12g\n",steps,niter,max_iter,worst_f,worst_t);
        return 0;
    }catch(const std::exception& e){std::snprintf(why,512,"%s",e.what());return 1;}
}
