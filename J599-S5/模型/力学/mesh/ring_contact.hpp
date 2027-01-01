#pragma once
#include "working_thread.hpp"
#include "surface.hpp"
#include "flank.hpp"
#include "frames.hpp"
#include "contact_clock.hpp"
// Passive ring contact adapter. Provides only geometric points, a convergence time
// rule and MuJoCo contact rows. No prescribed lead, joint velocity or trajectory.
namespace j599 {
using namespace gauge;
inline threaded::Xform frame(const Pose& a) {
 const auto&r=a.r;return {{r[0],r[3],r[6]},{r[1],r[4],r[7]},{r[2],r[5],r[8]},{a.p[0],a.p[1],a.p[2]}};
}
struct RingContact {
    threaded::Scene surface;
    ContactClock clock{.0004,-5,.025,0.};
    double mu;
    explicit RingContact(const char* binary,double thread_friction=s5::mu_thread):mu(thread_friction) {
        if(!(0.<=mu && mu<1.))throw std::invalid_argument("invalid thread friction");
        surface.init(binary);surface.skin=clock.window;
    }
    void scan(const Pose& socket_in_ring){
        surface.scan(frame(socket_in_ring));
        for(auto& u:surface.contacts) if (u.d<=surface.skin) u.n=Flank::normal(surface.frame,u);
        auto& checks=surface.cross;
        if(checks.orphan||checks.active!=checks.projected||checks.covered!=checks.active)
            throw std::runtime_error("thread crossing unrepresented");
        if(surface.min_d < -surface.penetration)throw std::runtime_error("thread contact unresolved at this step size");
    }
    int add(const mjModel*m,mjData*d,int socket_id,int ring_id,const Pose& ring_in_world) const {
        auto before=d->ncon;
        for(auto& u:surface.contacts){
            if(u.d>clock.contact)continue; // touching is included
            V3 p=ring_in_world.apply({u.p.x,u.p.y,u.p.z});
            V3 n=map3(ring_in_world.r,{u.n.x,u.n.y,u.n.z});
            if(!std::isfinite(u.d+p[0]+p[1]+p[2])||std::abs(u.n.norm2()-1.)>1.e-8)
                throw std::runtime_error("non-finite contact");
            mjContact c{};c.dist=u.d;c.includemargin=clock.contact;c.dim=3;c.efc_address=-1;
            c.geom1=c.geom[0]=socket_id;c.geom2=c.geom[1]=ring_id;
            c.flex[0]=c.flex[1]=c.elem[0]=c.elem[1]=c.vert[0]=c.vert[1]=-1;
            std::copy_n(p.data(),3,c.pos);std::copy_n(n.data(),3,c.frame);
            V3 axis=std::abs(n[2])<.85?V3{0.,0.,1.}:V3{1.,0.,0.};
            auto a=cross(axis,n);mju_normalize3(a.data());auto b=cross(n,a);
            std::copy_n(a.data(),3,c.frame+3);std::copy_n(b.data(),3,c.frame+6);
            c.friction[0]=c.friction[1]=mu;c.friction[2]=.01;c.friction[3]=c.friction[4]=.001;
            c.solimp[0]=.996;c.solimp[1]=.999;c.solimp[2]=.02;c.solimp[3]=.5;c.solimp[4]=2.;
            c.solref[0]=clock.tau;c.solref[1]=1.;
            if(mj_addContact(m,d,&c))throw std::runtime_error("fixture contact capacity");
        }
        if(surface.cross.active&&d->ncon==before)throw std::runtime_error("no contact row at intersection");
        return d->ncon-before;
    }
    // Rigid motion of the ring in world space relative to the fixed gauge.
    // Narrow-band normal velocities are distinct from the maximum tangential speed.
    // All points outside the band keep the full motion bound. This is a predictor,
    // not a proof for arbitrary impacts. Crossings are still checked at each substep.
    double time_step(double rem,const Pose& ring,V3 v,V3 omega,double acceleration) const {
        auto size=[](const V3 &p){return std::sqrt(p[0]*p[0]+p[1]*p[1]+p[2]*p[2]);};
        const double all=size(v)+27.*size(omega);
        double dt=clock.dt(rem,clock.window,all,acceleration);
        if(surface.min_d>=clock.window)return dt;
        double vn=0.;
        for(auto& u:surface.contacts) if (u.d<clock.window){
            auto n=map3(ring.r,{u.n.x,u.n.y,u.n.z});
            auto p=map3(ring.r,{u.p.x,u.p.y,u.p.z});
            auto vel=cross(omega,p);
            double speed=0.;
            for(int j=0;j<3;j++)speed+=(vel[j]+v[j])*n[j];
            vn=std::max(vn,std::abs(speed));
        }
        return std::min(dt,clock.dt(rem,surface.min_d,vn,acceleration));
    }
    // For an otherwise unconstrained experiment. An integrating simulator should
    // assemble ALL constraints before the shared solve. Do not call twice.
    static void step2(const mjModel*m,mjData*d) {
        if(d->ncon){
            mj_makeConstraint(m,d);mj_island(m,d);mj_transmission(m,d);mj_projectConstraint(m,d);mj_fwdVelocity(m,d);
        }
        mj_step2(m,d);
        for(int k=0;k<mjNWARNING;k++)if(d->warning[k].number)throw std::runtime_error("solver warning");
    }
};
}
