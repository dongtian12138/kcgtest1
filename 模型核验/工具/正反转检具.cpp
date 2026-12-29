// Prescribed-motion, isolated reaction test. The production contact header
// (including the constraint calibration) is compiled without changes.
// No controller and no added friction, locking element or external teeth.
#include "coupling.hpp"
#include <array>
#include <vector>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <stdexcept>
namespace {
struct Sample { double torque, force, normal, count, thrust, residual, closure, work, vmax; };
Sample test(mjModel* m,mjData* d,double spin,double speed,double play,double slide,bool forward){
    const int j=mj_name2id(m,mjOBJ_JOINT,"spin");
    const int g=mj_name2id(m,mjOBJ_JOINT,"play");
    if(j<0 || g<0 || m->nq!=30 || m->nv!=29 || m->jnt_qposadr[j]!=29 ||
       m->jnt_dofadr[j]!=28 || m->jnt_qposadr[g]!=28) throw std::runtime_error("unexpected live rig");
    mj_resetData(m,d);
    // Put the entire connector in clear space. Hold the base pose. Its ring
    // is still articulated via the original coaxial hinge and slide.
    d->qpos[21]=0.; d->qpos[22]=-1300.; d->qpos[23]=1500.;
    d->qpos[28]=play; d->qpos[29]=spin;
    d->qvel[27]=slide; d->qvel[28]=speed;
    mj_step1(m,d);
    coupling::Inside u; u.add(m,d);
    if(u.start!=0 || u.thrust<=u.start || (std::abs(play)<.5 && u.thrust!=u.end))
        throw std::runtime_error("other contact or missing detent");
    mj_makeConstraint(m,d);u.tune(m,d);
    mj_island(m,d);mj_transmission(m,d);mj_projectConstraint(m,d);mj_fwdVelocity(m,d);
    // Inverse constraint update at zero generalized acceleration.
    mju_zero(d->qacc,m->nv);
    std::vector<double> jar(d->nefc);
    mju_scl(jar.data(),d->efc_aref,-1,d->nefc);
    mj_constraintUpdate(m,d,jar.data(),nullptr,0);
    Sample ans{};
    ans.count=u.thrust-u.start;ans.thrust=u.end-u.thrust;
    const double* axis=d->xaxis+3*j;
    const double* origin=d->xanchor+3*j;
    double from_contacts=0.,axial=0.;
    for(int k=u.start;k<u.end;++k){
        const auto& c=d->contact[k];
        if(c.efc_address<0)throw std::runtime_error("inactive");
        double w[6]{},r[3],f[3],t[3];
        mj_contactForce(m,d,k,w);
        mju_sub3(r,c.pos,origin);
        mju_mulMatTVec3(f,c.frame,w);
        mju_cross(t,r,f);
        from_contacts+=mju_dot3(t,axis)*1.e-6;
        axial+=mju_dot3(f,d->xaxis+3*g)*.001;
        if(k<u.thrust)ans.normal+=w[0]*.001;
    }
    ans.torque=-d->qfrc_constraint[28]*1.e-6;
    ans.force=-d->qfrc_constraint[27]*.001;
    ans.work=ans.torque*speed+ans.force*slide*.001;
    ans.residual=std::max(std::abs(ans.torque+from_contacts),.001*std::abs(ans.force+axial));
    if(forward){
        // Independent validation of the inverse result. Compute the reaction
        // drive of the bench and then allow the regular forward solver to act.
        mj_fwdActuation(m,d);
        std::vector<double> Q(m->nv);
        mju_copy(Q.data(),d->qfrc_constraint,m->nv);
        for(int v=0;v<m->nv;v++)
            d->qfrc_applied[v]=d->qfrc_bias[v]-d->qfrc_passive[v]-d->qfrc_actuator[v]-Q[v];
        mju_zero(d->qacc_warmstart,m->nv);
        mj_fwdAcceleration(m,d);mj_fwdConstraint(m,d);
        ans.closure=std::abs(d->qfrc_constraint[28]-Q[28])*1.e-6;
        ans.vmax=std::abs(d->qacc[28])*m->opt.timestep;
    }
    return ans;
}
}
extern "C" int run_probe(mjModel* m,mjData* d,int count,const double* input,double* output){
    static_assert(sizeof(Sample)==9*sizeof(double));
    try {
        for(int i=0;i<count;i++){
            auto x=input+i*5;
            auto y=test(m,d,x[0],x[1],x[2],x[3],x[4]>.5);
            std::memcpy(output+9*i,&y,sizeof(y));
        }
        return 0;
    }catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());return 1;}
}
