#include "三维求解.hpp"
// Internal mechanics. Body and captive ring already share a concentric hinge and a slide.
// The collar reactions and the pawl forces are equal and opposite contacts inside that pair.
// Units kg, mm, s. No desired rotation or axial target is passed to this code.
#pragma once
#include "robot.hpp"
#include <mujoco/mujoco.h>
#include <algorithm>
#include <cmath>
#include <stdexcept>
namespace coupling {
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
    z.dist=gap;z.dim=3;z.efc_address=-1;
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
struct Inside {
    int start,thrust,end;
    void add(const mjModel* m,mjData* d){
        start=thrust=end=d->ncon;
        if(m->nq!=3 || m->jnt_range[2*(m->njnt-2)+1]<.55)return;
        if(m->opt.solver!=mjSOL_NEWTON || m->opt.cone!=mjCONE_ELLIPTIC)
            throw std::runtime_error("coupling requires elliptic Newton constraints");
        int a=mj_name2id(m,mjOBJ_GEOM,"thread_bound"),b=mj_name2id(m,mjOBJ_GEOM,"nut_bound");
        Pose original=Pose::body(d,m->geom_bodyid[a])*Pose{R3{-1.,0.,0.,0.,1.,0.,0.,0.,-1.},V3{}};
        const double play=d->qpos[1],spin=d->qpos[2];
        // Six 0.3 mm balls. Two staggered rows of 48 extruded teeth.
        // Each ball centre lies inside its row, even at the 0.6 mm backup limit.
        // The distance to the row is therefore a 2-D segment-distance problem.
        // Distinct neighbouring teeth may both touch near the valley.
        for(int row=0;row<2;row++){
            constexpr double step=pi/24.;
            double shift=.5*step*row;
            double z=(row?-19.50:-17.20)+play;
            for(int pawl=0;pawl<3;pawl++){
                const double theta=spin+pawl*(2.*pi/3.);
                V3 ball=radial(19.49,theta,z);
                int tooth=int(std::floor((theta-shift)/step));
                for(int i=tooth-1;i<=tooth+1;i++){
                    const double a0=i*step+shift;
                    V3 p=radial(19.25,a0,z),q=radial(19.43,a0+.5*step,z),r=radial(19.25,a0+step,z);
                    auto on=[&](V3 x,V3 y){
                        auto d=minus(y,x);
                        return plus(x,scale(std::clamp(dot(minus(ball,x),d)/dot(d,d),0.,1.),d));
                    };
                    auto f=on(p,q),g=on(q,r);
                    auto w=dot(minus(ball,f),minus(ball,f))<=dot(minus(ball,g),minus(ball,g))?f:g;
                    auto n=minus(ball,w);double dist=mju_normalize3(n.data());
                    if(dist>=.30)continue;
                    auto mid=plus(w,scale(.5*(dist-.30),n));
                    append(m,d,a,b,original.apply(mid),map3(original.r,n),dist-.30,.45);
                }
            }
        }
        thrust=d->ncon;
        // 16 spherical thrust pads oppose two flat internal shoulders.
        // Plane half-extent 19.9644 mm covers the pad circle at all swivel angles.
        if(std::abs(play)>.5){
            double sign=play>0.?1.:-1.;
            double gap=.5-std::abs(play);
            for(int j=0;j<16;j++){
                V3 x=radial(19.5199,(j+.5)*pi/8.,-21.7677988-sign*(.1+.5*gap));
                append(m,d,a,b,original.apply(x),map3(original.r,{0.,0.,-sign}),gap,.20);
            }
        }
        end=d->ncon;
    }
    // The exported ratchet material has a normal spring (50,807 N/m)
    // and a dashpot (1 N s/m). A/B share the radial constraints, so their
    // inverse effective mass must not replace the physical spring constant.
    // Reference acceleration R_n*(k*compression - c*velocity) yields this
    // normal law up to the finite acceleration correction a_n / R_n.
    // Two tangents share the Coulomb cone. Test normal error and friction work.
    void tune(mjModel* m,mjData* d){
        constexpr double spring=50807.3828125,damping=1.;
        constexpr double Rn=10000.,Rt=.001;
        for(int i=start;i<thrust;i++){
            mjContact& z=d->contact[i];int j=z.efc_address;
            if(j<0||d->efc_type[j]!=mjCNSTR_CONTACT_ELLIPTIC)throw std::runtime_error("pawl contact missing");
            for(int k=0;k<3;k++){
                d->efc_R[j+k]=k?Rt:Rn;d->efc_D[j+k]=1./d->efc_R[j+k];
                auto* kb=d->efc_KBIP+4*(j+k);
                kb[0]=k?0.:spring*Rn/kb[2];kb[1]=k?1./m->opt.timestep:damping*Rn;
                d->efc_diagApprox[j+k]=d->efc_R[j+k]*kb[2]/(1.-kb[2]);
            }
            z.mu=z.friction[0]*std::sqrt(Rt/Rn);
        }
    }
    void solve(mjModel* m,mjData* d,bool compact=false){
        if(compact||d->ncon!=start){
            mj_makeConstraint(m,d);tune(m,d);
            mj_island(m,d);mj_transmission(m,d);mj_projectConstraint(m,d);mj_fwdVelocity(m,d);
        }
        mj_step2(m,d);
    }
};
}

#include "surface.hpp"
#include "insert_load.hpp"
#include <fstream>
namespace mating {
using namespace research;
using std::max;using std::min;using std::abs;
using threaded::V;
using threaded::Xform;
inline V3 to3(V v){return {v.x,v.y,v.z};}
inline V ve(V3 v){return {v[0],v[1],v[2]};}
inline Xform tf(const Pose& f){
    auto& r=f.r;return {{r[0],r[3],r[6]},{r[1],r[4],r[7]},{r[2],r[5],r[8]},ve(f.p)};
}
inline double dot3(V3 a,V3 b){return mju_dot3(a.data(),b.data());}
struct Meter {
    int n=0;
    double normal=0.,peak=0.,gap=1e6;
    V3 force{},moment{};
    void add(V3 p,V3 f,double load,double dist){
        normal+=load;peak=max(load,peak);force=plus(force,f);n++;
        gap=min(gap,dist);moment=plus(moment,cross(p,f));
    }
};
enum Group {ITEM,NUT,GUIDE,THREAD,STOP,BAND,SEAL,OTHER,PAWL,THRUST,BORE,CLIP,GROUPS};
struct Readout {
    Meter group[GROUPS];
    V3 body{},ring{},z{},r{};
    int unknown=0;
    const Meter& operator[](Group g)const{return group[g];}
};
// Keep the two B4 reporting symbols. M2 retains its own 0.020 mm guard
// in contact(), ahead of the independent B4 check. Neither is a command.
struct ModelScene : threaded::Scene {
    static constexpr double legacy_depth=.020;
    static constexpr double lookup_depth=.080;
};
struct Plant {

    mjModel *m; mjData *d;
    struct { double dt; } sys;
    Pose sock,socket_inv,body,ring,hand;
    int shell_id,ring_id,plug_id;
    int first=-1;coupling::Inside inside;
    // Capacity only. No contacts bypass the checks inside add().
    static constexpr size_t capacity=1280;
    std::array<int,capacity> kind;
    ModelScene mesh;
    // Optional write-only diagnostics, recorded outside all controllers.
    std::ofstream m2log;
    Readout row;
    double mu=.45;
    int insert=0,elastic_start=0;
    bearing::Profile interface;
    bearing::Pack pack;
    double spring[capacity]{},damper[capacity]{};
    std::array<std::array<uint64_t,2>,capacity> pins;
    int loaded=0;
    double pawl_error=0.;
    void detail(const Pose& rel){
        elastic_start=d->ncon;
        if(!insert)return;
        pack.reset();
        interface.contacts(rel,pack);
        pack.submit([&](bearing::Source s,V3 p,V3 n,double gap,double k,double c,std::array<uint64_t,2> mask){
            if(!(insert & (1<<int(s))))return;
            if(d->ncon>=int(kind.size()))throw std::runtime_error("too many contact groups");
            auto type=s==bearing::BAND?BAND:s==bearing::BORE?BORE:s==bearing::CLIP?CLIP:SEAL;
            pins[d->ncon]=mask;
            spring[d->ncon]=k;
            damper[d->ncon]=c;
            add(type,plug_id,sock.apply(p),map3(sock.r,n),gap,.45);
        });
    }
    void solve(bool compact){
        if(compact||d->ncon!=first){
            mj_makeConstraint(m,d); inside.tune(m,d);
            for(int k=elastic_start;k<d->ncon;k++){
                auto& z=d->contact[k];int j=z.efc_address;
                if(j<0 || d->efc_type[j]!=mjCNSTR_CONTACT_ELLIPTIC)throw std::runtime_error("interface contact missing");
                // Quadrature weight of the condensed contact, relative to
                // an individual point. For coincident contacts with the same
                // normal and gap, the quadratic cost sum R*|f_i|^2 is exactly
                // R/weight * |sum f_i|^2. Separated positions are approximate.
                double weight=1.;
                if(kind[k]==CLIP)weight=spring[k]/interface.k_clip;
                if(kind[k]==SEAL)weight=spring[k]/(interface.k_seal/6.);
                if(!std::isfinite(weight)||weight<.99)throw std::runtime_error("invalid contact quadrature");
                const double rn=10000./weight,rt=.001/weight;
                for(int l=0;l<3;l++){
                    double r=l?rt:rn;
                    d->efc_R[j+l]=r; d->efc_D[j+l]=1./r;
                    auto* kb=d->efc_KBIP+4*(j+l);
                    kb[0]=l?0.:spring[k]*rn/kb[2];
                    kb[1]=l?1./sys.dt:damper[k]*rn;
                    d->efc_diagApprox[j+l]=r*kb[2]/(1.-kb[2]);
                }
                z.mu=z.friction[0]*std::sqrt(rt/rn);
            }
            mj_island(m,d);mj_transmission(m,d);mj_projectConstraint(m,d);mj_fwdVelocity(m,d);
        }
        fixture_check::equilibrium(m,d);
    }
    // Supply both tangent directions explicitly. The two geoms select the two
    // rigid bodies. Other collision geometry and collision masks are unaltered.
    void add(Group g,int geom,V3 p,V3 n,double gap,double friction,double margin=0.,
             double tc=.0016,double imp=.996,double width=.02){
        if(gap>margin)return;
        if(d->ncon>=int(kind.size()))throw std::runtime_error("contact workspace");
        kind[d->ncon]=int(g);
        mjContact c{};
        c.dist=gap;c.includemargin=margin;c.dim=3;c.efc_address=-1;
        c.geom1=c.geom[0]=shell_id;c.geom2=c.geom[1]=geom;
        c.flex[0]=c.flex[1]=c.elem[0]=c.elem[1]=c.vert[0]=c.vert[1]=-1;
        std::copy_n(p.data(),3,c.pos);
        std::copy_n(n.data(),3,c.frame);
        V3 axis=std::abs(n[2])<.85?V3{0.,0.,1.}:V3{1.,0.,0.};
        auto a=cross(axis,n);mju_normalize3(a.data());auto b=cross(n,a);
        std::copy_n(a.data(),3,c.frame+3);std::copy_n(b.data(),3,c.frame+6);
        c.friction[0]=c.friction[1]=friction;
        c.friction[2]=.01;c.friction[3]=c.friction[4]=.001;
        c.solimp[0]=imp;c.solimp[1]=max(.999,imp);c.solimp[2]=width;c.solimp[3]=.5;c.solimp[4]=2.;
        c.solref[0]=tc;c.solref[1]=1.;
        if(mj_addContact(m,d,&c))throw std::runtime_error("MuJoCo contact buffer full");
    }
    // Numerical relaxation of the stiff metal thread contact only.
    static constexpr double thread_time_s=.0004;
    // These are solver diagnostics. The physical model alone sees the mesh.
    int nthread=0,nsheet=0;
    double normal_error=0.;
    void contact(){
        auto A=tf(ring.inverse()*sock);
        mesh.scan(A);
        nthread=nsheet=0;normal_error=0.;
        const auto nut_frame=tf(ring);
        for(const auto& c:mesh.contacts)if(c.d<mesh.skin){
           ++nthread;nsheet+=c.h.kind==3;
           const double unit=std::abs(c.n.norm2()-1.);
           if(unit>=1.e-8||!std::isfinite(unit)||!std::isfinite(c.d)||!std::isfinite(c.p.norm2()))
               throw std::runtime_error("thread normal or location invalid");
           normal_error=std::max(normal_error,unit);
           add(THREAD,ring_id,to3(nut_frame.map(c.p)),to3(nut_frame.rot(c.n)),c.d,mu,mesh.skin,thread_time_s);
        }
        if(mesh.cross.orphan||mesh.cross.active!=mesh.cross.projected||mesh.cross.active!=mesh.cross.covered ||
           (mesh.cross.active && (!nthread || mesh.min_d>0.)))
            throw std::runtime_error("unresolved triangle crossing");
        if(mesh.min_d < -mesh.penetration){
            std::fprintf(stderr,"M2 pre-step t=%.15g min_d_mm=%.16g bound_mm=%.16g depth=%.16g play=%.16g spin=%.16g active=%d covered=%d filled=%d\n",
                d->time,mesh.min_d,mesh.penetration,-(socket_inv*body).p[2],d->qpos[1],d->qpos[2],
                mesh.cross.active,mesh.cross.covered,mesh.cross.filled);
            throw std::runtime_error("unresolved thread penetration");
        }
        // Stop face origins from the 32 opposed metal boxes on the 17.5 mm circle.
        const auto rel=socket_inv*body;
        if(rel.p[2]<-13.8){
          for(int i=0;i<32;i++){
            double a=i*M_PI/16.;
            auto p=rel.apply({17.5*std::cos(a),17.5*std::sin(a),0.});
            auto g=p[2]+14.60499966;
            p[2]-=.5*g;
            add(STOP,plug_id,sock.apply(p),map3(sock.r,{0.,0.,1.}),g,.26,0.);
          }
        }
    }

};
}
