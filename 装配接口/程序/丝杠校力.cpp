// Two DOF dynamometer with the production sleeve, thread detection, material
// parameters and MuJoCo solver. The axial load and angular spring are external.
// No axial motion or angular speed is imposed on the nut.
#include "plant.hpp"
#include <memory>
#include <cstdio>
namespace mating {
struct LoadCell {
    mjModel*m; mjData*d;
    struct{double dt;}sys;
#include "production.inc"
    LoadCell(mjModel*model,mjData*live,const char*path):m(model),d(live){
        if(m->nq!=2||m->nv!=2||m->nu)throw std::runtime_error("fixture dimensions");
        sys.dt=m->opt.timestep;
        mesh.init(path);
        shell_id=mj_name2id(m,mjOBJ_GEOM,"wall0");
        plug_id=shell_id;
        ring_id=mj_name2id(m,mjOBJ_GEOM,"nut_bound");
        sock=Pose{R3{1.,0.,0.,0.,1.,0.,0.,0.,1.},V3{}};
        socket_inv=sock.inverse();body=sock;
        inside.end=0;
    }
    void sample(double F,double goal,double*o) {
        const double dt=m->opt.timestep;
        d->qfrc_applied[0]=1000.*F;
        d->qfrc_applied[1]=3.5e6*(goal-d->qpos[1])-30000.*d->qvel[1];
        mj_step1(m,d);
        if(d->ncon||d->nefc)throw std::runtime_error("external collision");
        ring=Pose::body(d,m->geom_bodyid[ring_id]);first=0;
        contact();elastic_start=d->ncon;
        if(d->ncon){
            mj_makeConstraint(m,d);metal_rows();
            mj_island(m,d);mj_transmission(m,d);mj_projectConstraint(m,d);mj_fwdVelocity(m,d);
        }
#ifdef J35_RESOLVE_METAL
        metal_slip();
        o[18]=last_iterations;o[19]=last_miss_N;
#endif
#ifdef J35_FINAL_BALANCE
        balanced_step();
#else
        mj_step2(m,d);
#endif
        for(int i=0;i<mjNWARNING;i++)if(d->warning[i].number)throw std::runtime_error("solver warning");
        // J*v_next, evaluated on the same (pre-step) Jacobian as the reactions.
        double vel[3*capacity]{};
        if(d->nefc>3*int(capacity))throw std::runtime_error("capacity");
        if(d->nefc)mj_mulJacVec(m,d,vel,d->qvel);
#ifdef J35_SHARED_SHELL
        const double shared=axial_resultant_N()/shell_rate;
#endif
        double normal=0.,power=0.,power_pos=0.,cone=0.,open=0.,gap=0.,glide=0.,dry=0.,tangent=0.;
        for(int i=0;i<d->ncon;i++){
            const auto& z=d->contact[i];const int j=z.efc_address;
            if(j<0||z.dim!=3||kind[i]!=THREAD)throw std::runtime_error("contact kind");
            const double*lambda=d->efc_force+j;
            const double f=lambda[0]*.001,fr=std::hypot(lambda[1],lambda[2])*.001;
            if(!(f>=0.))throw std::runtime_error("attractive pressure");
            normal+=f;cone=max(cone,fr-z.friction[0]*f);
            // kg mm/s^2 times mm/s -> microwatt
            const double W=(vel[j+1]*lambda[1]+vel[j+2]*lambda[2])*1.e-6;
            power+=W;power_pos+=max(0.,W);
            const double positive=z.dist+dt*vel[j];
            if(positive>0.&&f>1.e-8){open+=f;gap=max(gap,positive);}
            if(f>1.e-8)tangent+=fr;
            // The closed normal law alone does not include the cone's
            // normal adjustment during sliding. Quantify the difference.
#ifdef J35_SHARED_SHELL
            const double K=1000.*turn_rate,C=.7*std::sqrt(K*m->body_mass[m->geom_bodyid[ring_id]]);
            double expected=max(0.,-K*(positive+beta[i]*shared)-C*(vel[j]+max(0.,z.dist)/dt))/12000.;
#else
            const double K=8.e7,C=.7*std::sqrt(K*m->body_mass[m->geom_bodyid[ring_id]]);
            double expected=max(0.,-K*positive-C*(vel[j]+max(0.,z.dist)/dt))/12000.;
#endif
            dry+=expected;glide+=std::abs(expected-f);
        }
        o[0]=d->time;o[1]=d->qpos[0]-article::half;o[2]=d->qpos[1];o[3]=d->qvel[1];
        o[4]=d->qfrc_applied[1]*1.e-6;o[5]=d->qfrc_constraint[0]*.001;o[6]=d->qfrc_constraint[1]*1.e-6;
        o[7]=mesh.min_d;o[8]=normal;o[9]=cone;o[10]=power;o[11]=power_pos;
        o[12]=open;o[13]=gap;o[14]=glide;o[15]=dry;o[16]=tangent;o[17]=nthread;
    }
};
}
extern "C" int test(mjModel*m,mjData*d,const char*name,int n,double*plan,double*out,char*err){
    int i=0;
    try{
        auto cell=std::make_unique<mating::LoadCell>(m,d,name);
        for(;i<n;i++,out+=20,plan+=2)cell->sample(plan[0],plan[1],out);
    }catch(const std::exception&e){std::snprintf(err,256,"%s",e.what());}
    return i;
}
