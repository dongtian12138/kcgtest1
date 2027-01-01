// Internal mechanics. Body and captive ring already share a concentric hinge and a slide.
// Fixed ring stop, plain thrust shoulder and four symmetric rear followers, all unilateral.
// Units kg, mm, s. No desired rotation or axial target is passed to this code.
#pragma once
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#include "robot.hpp"
#include "mate_tables.hpp"
#include "kit.hpp"
#include "flange.hpp"
#include <mujoco/mujoco.h>
#include <algorithm>
#include <cmath>
#include <stdexcept>
namespace coupling {
// Project normal pressure at the *actual* post-step play. This has no
// influence on the state or controls. The output directory is optional.
struct AxialCheck {
    std::FILE* sink=nullptr;
    bool init=false;
    ~AxialCheck(){if(sink)std::fclose(sink);}
};
using namespace research;
inline void frame(mjContact& z,V3 p,V3 n){
    std::copy_n(p.data(),3,z.pos);
    std::copy_n(n.data(),3,z.frame);
    V3 axis=std::abs(n[2])<.85?V3{0.,0.,1.}:V3{1.,0.,0.};
    V3 a=cross(axis,n);mju_normalize3(a.data());V3 b=cross(n,a);
    std::copy_n(a.data(),3,z.frame+3);std::copy_n(b.data(),3,z.frame+6);
}
inline void append(const mjModel* m,mjData* d,int ga,int gb,V3 p,V3 n,double gap,double mu,double tc=.0014){
    mjContact z{};
    z.dist=gap;z.dim=mu>0.?3:1;z.efc_address=-1;
    z.geom1=z.geom[0]=ga;z.geom2=z.geom[1]=gb;
    z.flex[0]=z.flex[1]=z.elem[0]=z.elem[1]=z.vert[0]=z.vert[1]=-1;
    frame(z,p,n);
    z.friction[0]=z.friction[1]=mu;z.friction[2]=.01;z.friction[3]=z.friction[4]=.001;
    z.solimp[0]=.998;z.solimp[1]=.9999;z.solimp[2]=.01;z.solimp[3]=.5;z.solimp[4]=2.;
    z.solref[0]=tc;z.solref[1]=1.;
    if(mj_addContact(m,d,&z))throw std::runtime_error("coupling buffer");
}
constexpr double pi=3.14159265358979323846;
inline double dot(V3 a,V3 b){return mju_dot3(a.data(),b.data());}
inline V3 radial(double r,double theta,double z){return {r*std::cos(theta),r*std::sin(theta),z};}
// Inside coupling namespace. Use the actual joint frame, without touching actuator state.
// The same final-iterate correction as in the mounted model.
struct FreeBearingBalance {
    mjModel* m=nullptr;
    mjData* d=nullptr;
    int first=0,elastic_start=0;
    std::vector<double> hess,ma,rhs,step_delta,jar,draw,dx;
    double projection_residual(){
        const int n=m->nv;
        ma.resize(n);rhs.resize(n);step_delta.resize(n);jar.resize(d->nefc);
        mj_mulM(m,d,ma.data(),d->qacc);
        for(int x=0;x<n;x++)rhs[x]=d->qfrc_smooth[x]+d->qfrc_constraint[x]-ma[x];
        mj_solveM(m,d,step_delta.data(),rhs.data(),1);
        mj_mulJacVec(m,d,jar.data(),step_delta.data());
        double total=0.;
        for(int i=first;i<elastic_start;i++){
            const int a=d->contact[i].efc_address;
            if(a<0)throw std::runtime_error("missing contact in velocity check");
            const double bound=.001*std::abs(jar[a])*d->efc_D[a];
            if(!std::isfinite(bound))throw std::runtime_error("invalid force projection");
            total+=bound;
        }
        return total;
    }
    void balance(){
        if(first>=elastic_start)return;
        // 1/100 of the outer sliding-load iteration tolerance.
        constexpr double tol=1.e-6;
        if(projection_residual()<=tol)return;
        if(mj_isSparse(m))throw std::runtime_error("requires dense reduced model");
        const int nv=m->nv;
        hess.resize(nv*nv);draw.resize(nv);
        auto update=[&](){
            mj_mulJacVec(m,d,jar.data(),d->qacc);
            mju_subFrom(jar.data(),d->efc_aref,d->nefc);
            mj_constraintUpdate(m,d,jar.data(),nullptr,1);
            return projection_residual();
        };
        double remaining=update();
        for(int j=0;j<6 && remaining>tol;j++){
            // Exact Hessian of the current local contact mode.
            mj_fullM(m,hess.data(),d->qM);
            for(int a=0;a<d->nefc;a++){
                const int state=d->efc_state[a];
                if(state!=mjCNSTRSTATE_QUADRATIC&&state!=mjCNSTRSTATE_CONE)continue;
                const auto* c=state==mjCNSTRSTATE_CONE?d->contact+d->efc_id[a]:nullptr;
                const int size=c?c->dim:1;
                const auto* J=d->efc_J+a*nv;
                for(int i=0;i<size;i++){
                    if(c)mju_mulMatTVec(ma.data(),J,c->H+i*size,size,nv);
                    else mju_scl(ma.data(),J,d->efc_D[a],nv);
                    for(int q=0;q<nv;q++)if(J[i*nv+q]!=0.)
                        mju_addToScl(hess.data()+q*nv,ma.data(),J[i*nv+q],nv);
                }
                a+=size-1;
            }
            if(mju_cholFactor(hess.data(),nv,mjMINVAL)!=nv)throw std::runtime_error("singular polish");
            mju_cholSolve(step_delta.data(),hess.data(),rhs.data(),nv);
            mju_copy(draw.data(),d->qacc,nv);
            // Try a full Newton step. Backtrack on a contact-mode change.
            double prev=remaining;
            dx=step_delta;
            double scale=1.;
            for(int line=0;line<=6;line++,scale*=.5){
                mju_addScl(d->qacc,draw.data(),dx.data(),scale,nv);
                remaining=update();
                if(remaining<prev)break;
            }
            if(!(remaining<prev)){
                mju_copy(d->qacc,draw.data(),nv);update();break;
            }
        }
    }
    void balanced_step(){
        if(first>=elastic_start){mj_step2(m,d);return;}
        mj_fwdActuation(m,d);mj_fwdAcceleration(m,d);mj_fwdConstraint(m,d);
        balance();
        mj_sensorAcc(m,d);mj_checkAcc(m,d);
        if(m->opt.enableflags&mjENBL_FWDINV)mj_compareFwdInv(m,d);
        if(m->opt.integrator==mjINT_IMPLICITFAST || m->opt.integrator==mjINT_IMPLICIT)mj_implicit(m,d);
        else mj_Euler(m,d);
    }

    void process(mjModel* mod,mjData* live,int i,int stop){
        m=mod;d=live;first=i;elastic_start=stop;
        balanced_step();
    }
};
// S5: contact only. Concentric ring and plug have two relative DOFs,
// positive q_play closes the front, positive hinge is CW at the cable end.
// x = (travel/2 - q_play). The cam is a material surface carried by the shell.
// There is no coupling-state flag, transmitted-torque trigger, prescribed stroke,
// motor-friction row, preload, support force in the gap, or extern torque injection.
struct Inside {
    static constexpr int count=4, channels=3*count;
    int start=0,thrust=0,end=0;
    double phase=0.,height=0.,ramp_gradient=0.,x=0.,roll=0.;
    double normal_K[channels]{},normal_C[channels]{},tangent_K[channels]{};
    double old_stretch[channels]{},clearance[channels]{};
    double slope_n[channels]{},slope_t[channels]{};
    bool cam(int i)const{return i>=thrust+2*count&&i<end;}
    bool front(int i)const{return i>=thrust&&i<thrust+count;}
    static double wrap(double q) {
        return q-article::base_per_radian*std::floor(q/article::base_per_radian+.5);
    }
    static double shape(double u,double* derivative=nullptr){
        // Support of the paired bevels. The slope continues into the shell
        // before lift to preserve the finite elastic overlap at the foot.
        using namespace article;
        const double d=std::abs(u)-crest_half;
        const double dir=std::copysign(1.,u);
        const double t=std::max(0.,d);
        if(crown_blend>0. && t<crown_blend){
            if(derivative)*derivative=-dir*cam_slope*t/crown_blend;
            return cam_height-.5*cam_slope*t*t/crown_blend;
        }
        if(derivative)*derivative=(d<0.?0.:-dir*cam_slope);
        return cam_height-cam_slope*(t-.5*crown_blend);
    }
    static double rise(double theta){
        return std::max(0.,shape(wrap(theta+article::cam_phase)));
    }
    // At a crest the start-of-step tangent may predict compression after
    // the follower has already cleared. Use the actual support height at
    // the implicit endpoint in the pressure equation. No angle servo.
    double normal_defect(int i,double increment)const{
        if(!cam(i) || std::abs(phase)>article::cam_width+.18)return 0.;
        const double h1=shape(wrap(phase+increment));
        return (height+ramp_gradient*increment-h1)*std::abs(slope_n[i-start]);
    }
    // Uniform axial pressure over a ring => work at its area-weighted radius.
    // For the four contacts, the force, power and spin moment are identical to
    // those of their scalar counterpart; each patch carries only 1/4 stiffness.
    void add(const mjModel* m,mjData* d){
        using namespace article;
        start=thrust=end=d->ncon;
        if(m->njnt<2 || mj_name2id(m,mjOBJ_JOINT,"spin")<0)return;
        if(mj_name2id(m,mjOBJ_JOINT,"spin")!=m->njnt-1 ||
           mj_name2id(m,mjOBJ_JOINT,"play")!=m->njnt-2 ||
           m->jnt_range[2*(m->njnt-2)+1]<half)throw std::runtime_error("S5 ring coordinate contract");
        if(m->nuserdata!=channels+128+3*292 || m->opt.solver!=mjSOL_NEWTON || m->opt.cone!=mjCONE_ELLIPTIC)
            throw std::runtime_error("S5 state or constraint layout mismatch");
        const int core=mj_name2id(m,mjOBJ_GEOM,"thread_bound"),ring=mj_name2id(m,mjOBJ_GEOM,"nut_bound");
        if(core<0||ring<0)throw std::runtime_error("missing shell or coupling nut");
        const int a=m->geom_bodyid[core],b=m->geom_bodyid[ring];
        if(m->body_parentid[b]!=a)throw std::runtime_error("unexpected sleeve parent");
        const Pose ref=Pose::body(d,a)*Pose{R3{-1.,0.,0.,0.,1.,0.,0.,0.,-1.},V3{}};
        x=half-d->qpos[m->nq-2];roll=d->qpos[m->nq-1];
        phase=wrap(roll+cam_phase);
        height=shape(phase,&ramp_gradient);
        // Normal and tangent are work-conjugate to the axial and circumferential
        // speed. The radial tangent is identically stationary on this hinge.
        for(int family=0;family<3;family++){
            const bool face=family==2,forward=family==0;
            const double radius=forward?collar:cam_radius;
            const double dh=face?ramp_gradient:0.;
            const double f=(forward?-1.:1.)/std::hypot(1.,dh/radius),b0=f*dh/radius;
            const double gap=forward?x:2.*half-x-(face?height:0.);
            const double mu=forward?bearing_mu:clutch_mu;
            const double k=1000.*(face?k_cam:k_bearing);
            const double inv=f*f*(1./m->body_mass[a]+1./m->body_mass[b])+
                         (radius*b0)*(radius*b0)/nut_izz;
            const double damping=2.*damping_ratio*std::sqrt(k/inv);
            for(int j=0;j<count;j++){
                const int i=family*count+j;
                const double ang=roll+j*(2.*pi/count);
                const double base=forward?front_z:rear_z-(face?std::max(0.,height):0.);
                const double s=base+(forward?.5:-.5)*gap;
                const V3 p=radial(radius,ang,-s);
                const V3 n=radial(-b0,ang+pi*.5,f);
                append(m,d,core,ring,ref.apply(p),map3(ref.r,n),gap*std::abs(f),mu,.00065);
                auto& row=d->contact[d->ncon-1];
                const auto e=map3(ref.r,radial(forward?-1.:1.,ang,0.));
                const auto t=cross(v3(row.frame),e);
                std::copy_n(e.data(),3,row.frame+3);
                std::copy_n(t.data(),3,row.frame+6);
                normal_K[i]=k/count;normal_C[i]=damping/count;tangent_K[i]=normal_K[i]*shear_ratio;
                clearance[i]=row.dist;old_stretch[i]=d->userdata[i];
                slope_n[i]=f;slope_t[i]=-b0*radius;
            }
        }
        end=d->ncon;
    }
    void tune(mjModel*m,mjData*d){
        const double dt=m->opt.timestep;
        for(int i=start;i<end;i++){
            mjContact&z=d->contact[i];const int j=z.efc_address,k=i-start;
            if(j<0||d->efc_type[j]!=(z.dim==1?mjCNSTR_CONTACT_FRICTIONLESS:mjCNSTR_CONTACT_ELLIPTIC))
                throw std::runtime_error("missing S5 thrust contact");
            const double Rn=1./(dt*(normal_K[k]*dt+normal_C[k])), Rt=1./(tangent_K[k]*dt*dt);
            d->efc_margin[j]=0.;
            if(z.dim==3)d->efc_pos[j+2]=old_stretch[k];
            for(int l=0;l<z.dim;l++){
                const double rr=l?Rt:Rn;
                d->efc_R[j+l]=rr;d->efc_D[j+l]=1./rr;
                auto *kb=d->efc_KBIP+4*(j+l);
                kb[0]=l?(l==2?1./(dt*dt*kb[2]):0.):(z.dist>0.?1./(dt*dt):normal_K[k]*Rn)/kb[2];
                kb[1]=1./dt;
                d->efc_diagApprox[j+l]=rr*kb[2]/(1.-kb[2]);
            }
            z.mu=z.friction[0]*std::sqrt(Rt/Rn);
        }
    }
    double predicted(const mjModel*m,const mjData*d,int j)const{
        // Relative normal speed on the frozen contact Jacobian, from integrated qvel.
        const int i=j-start;
        const double dt=m->opt.timestep,v=slope_n[i]*d->qvel[m->nv-2]+slope_t[i]*d->qvel[m->nv-1];
        const double g=clearance[i];
        const double u=v+normal_defect(j,d->qpos[m->nq-1]-roll)/dt;
        return std::max(0.,-normal_K[i]*(g+dt*u)-normal_C[i]*(u+std::max(g,0.)/dt));
    }
    double exact_gap(const mjModel*m,const mjData*d,int j)const{
        const double now=article::half-d->qpos[m->nq-2];
        return (front(j)?now:2.*article::half-now-(cam(j)?shape(wrap(d->qpos[m->nq-1]+article::cam_phase)):0.))*std::abs(slope_n[j-start]);
    }
    void save_stretch(const mjModel*m,mjData*d)const{
        if(start==end)return;
        if(m->nuserdata!=channels+128+3*292||end-start!=channels)throw std::runtime_error("S5 spring history lost");
        for(int j=start;j<end;j++){
            const auto&z=d->contact[j];const int i=j-start;
            d->userdata[i]=z.dim==3?-d->efc_force[z.efc_address+2]/tangent_K[i]:0.;
        }
    }
    void record(const mjModel*m,const mjData*d)const{
        if(start==end)return;
        static thread_local AxialCheck logger;
        if(!logger.init){
            logger.init=true;
            const char* path=std::getenv("J35_BEARING_LOG");
            if(path){logger.sink=std::fopen(path,"ab");if(!logger.sink)throw std::runtime_error("bearing log");}
        }
        if(!logger.sink)return;
        double frames[9]{d->time,m->opt.timestep};
        for(int j=start;j<end;j++){
            const auto& z=d->contact[j];const int l=z.efc_address;
            const double n=.001*d->efc_force[l],q=.001*predicted(m,d,j),g=exact_gap(m,d,j);
            frames[2]+=n;frames[3]+=q;frames[4]+=std::abs(n-q);
            if(g>0.)frames[5]+=n;
            if(g>1.e-7&&n>1.e-5)frames[6]+=n;
            if(z.dim==3)frames[7]=std::max(frames[7],.001*std::hypot(d->efc_force[l+1],d->efc_force[l+2])-z.friction[0]*n);
            if(z.dim==1&&g<0.)frames[8]+=n;
        }
        if(std::fwrite(frames,sizeof(frames),1,logger.sink)!=1)throw std::runtime_error("bearing log");
    }
    void prepare_pressure(mjModel* m,mjData* d,int elastic_start,
         int& last_iterations,double& last_miss_N,const int* family=nullptr,
         int clip_id=-1,const double* axis=nullptr,int shield_id=-1)const{
        static thread_local std::vector<double> aref0,jac_acc;
        last_iterations=0;last_miss_N=0.;
        // A CLIP or shield row describes the resultant of a spring supported radially.
        // With n the normal and z the socket axis, c=n.z and h^2=1-c^2.
        // The tangent force Ft has radial projection -(c/h)*(Ft.z).
        // Keep h*Fn-(c/h)*(Ft.z) equal to the original radial spring force.
        // This reduces to the pin-table denominators 1-/+ mu*slope on axis.
        const int limit=family?d->ncon:elastic_start;
        if(thrust>=limit)return;
        auto selected=[&](int i){return i<elastic_start || family[i]==clip_id || family[i]==shield_id;};
        auto radial_correction=[&](int i){
            if(i<elastic_start)return 0.;
            const auto& z=d->contact[i];
            const int j=z.efc_address;
            const double c=mju_dot3(z.frame,axis), h2=1.-c*c;
            if(!(h2>z.friction[0]*z.friction[0]*c*c))
                throw std::runtime_error("radially driven contact outside non-wedging law");
            const double ft_z=mju_dot3(z.frame+3,axis)*d->efc_force[j+1]
                             +mju_dot3(z.frame+6,axis)*d->efc_force[j+2];
            return d->efc_R[j]*(c/h2)*ft_z;
        };
        aref0.resize(limit);jac_acc.resize(d->nefc);
        bool active=false;
        for(int i=thrust;i<limit;++i){
            if(!selected(i))continue;
            const auto& z=d->contact[i];
            if(z.dim!=3)continue;
            const int j=z.efc_address;active=true;
            aref0[i]=d->efc_aref[j];
            if(z.friction[0]!=z.friction[1])throw std::runtime_error("anisotropic metal friction");
            d->efc_aref[j]-=z.friction[0]*std::hypot(d->efc_aref[j+1],d->efc_aref[j+2]);
        }
        if(!active)return;
        // Zero iterations use only previous velocity. Further corrections do not
        // advance state, the actuator, elastic memory or wire.
        // Most steps finish on the undamped fixed-point path. At abrupt
        // stick/slip release on the coarse check step it may need more
        // corrections. Extend the inner solve only. Never accept a missed
        // residual or adjust time, position, loads or material coefficients.
        constexpr int max_iter=640;
        if(!max_iter)return;
        mj_fwdActuation(m,d);mj_fwdAcceleration(m,d);
        for(int iter=0;iter<max_iter;++iter){
            mj_fwdConstraint(m,d);
            mj_mulJacVec(m,d,jac_acc.data(),d->qacc);
            double sum=0.;
            for(int i=thrust;i<limit;++i){
            if(!selected(i))continue;
                const auto& z=d->contact[i];
                if(z.dim!=3)continue;
                const int j=z.efc_address;
                auto sliding=[&](int k){
                    return jac_acc[j+k]-d->efc_aref[j+k]+d->efc_R[j+k]*d->efc_force[j+k];
                };
                const double dt=m->opt.timestep;
                const double increment=dt*(d->qvel[m->nv-1]+dt*d->qacc[m->nv-1]);
                const double support=normal_defect(i,increment);
                const double want=aref0[i]-z.friction[0]*std::hypot(sliding(1),sliding(2))
                                  +radial_correction(i)-support/(dt*dt);
                const double delta=want-d->efc_aref[j];
                // An open normal constraint outside the cone even for
                // zero correction cannot affect this pressure residual.
                const double margin=jac_acc[j]-aref0[i]-z.friction[0]*std::hypot(
                  jac_acc[j+1]-d->efc_aref[j+1],jac_acc[j+2]-d->efc_aref[j+2]);
                if(i>=elastic_start||margin<=0.||d->efc_force[j]>0.||support< -1e-8)sum+=.001*std::abs(delta)*d->efc_D[j];
                if(iter<64) d->efc_aref[j]+=delta;
                else d->efc_aref[j]+=delta*(iter<240 ? .5 : .20);
            }
            last_iterations=iter+1;last_miss_N=sum;
            if(sum<1.e-5)return;
        }
        throw std::runtime_error("S5 pressure iteration did not converge");
    }
    void solve(mjModel* m,mjData* d,bool compact=false){
        if(compact||d->ncon!=start){
            mj_makeConstraint(m,d);tune(m,d);
            mj_island(m,d);mj_transmission(m,d);mj_projectConstraint(m,d);mj_fwdVelocity(m,d);
        }
        int iter=0;double residual=0.;
        prepare_pressure(m,d,end,iter,residual);
        static thread_local FreeBearingBalance closure;
        closure.process(m,d,thrust,end);save_stretch(m,d);record(m,d);
    }
};
inline void advance(mjModel* m,mjData* d){
    kit::drive(m,d);mj_step1(m,d);bool compact=fixture::merge(m,d);Inside u;u.add(m,d);u.solve(m,d,compact);
}
}
