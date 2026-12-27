// Connector-only binding of coupling.hpp: 7 free-body coordinates, play, then spin.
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
        if(m->nq!=9 || m->jnt_range[2*(m->njnt-2)+1]<.55)return;
        if(m->opt.solver!=mjSOL_NEWTON || m->opt.cone!=mjCONE_ELLIPTIC)
            throw std::runtime_error("coupling requires elliptic Newton constraints");
        int a=mj_name2id(m,mjOBJ_GEOM,"thread_bound"),b=mj_name2id(m,mjOBJ_GEOM,"nut_bound");
        Pose original=Pose::body(d,m->geom_bodyid[a])*Pose{R3{-1.,0.,0.,0.,1.,0.,0.,0.,-1.},V3{}};
        const double play=d->qpos[7],spin=d->qpos[8];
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
    void solve(mjModel* m,mjData* d){
        if(d->ncon!=start){
            mj_makeConstraint(m,d);tune(m,d);
            mj_island(m,d);mj_transmission(m,d);mj_projectConstraint(m,d);mj_fwdVelocity(m,d);
        }
        mj_step2(m,d);
    }
};
inline void advance(mjModel* m,mjData* d){
    mj_step1(m,d);Inside u;u.add(m,d);u.solve(m,d);
}
}
