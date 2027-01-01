// Passive independent per-contact pressure, moment-arm and virtual-work ledger.
// Ring moments are computed about the connector axis at its own instantaneous
// centre. No field in this class is a measurement or a controller input.
#pragma once
#include "kit.hpp"
namespace kit {
using namespace research;
struct Pressure {
    double values[3][9]{};
    double ring_split[3][8]{};
    static double dot3(const V3& a,const V3& b){return mju_dot3(a.data(),b.data());}
    void add(const mjModel* m,const mjData* d,int k,int hand_geom,bool ring,double normal,
             const mjContact& c,V3 F,V3 spin, V3 tool,V3 axis){
        if(normal<=0.)return;
        const int id=m->geom_bodyid[hand_geom],j=digits[k];
        const V3 x=v3(c.pos),rel=minus(x,tool),A=v3(d->xanchor+j*3),B=v3(d->xanchor+3*(j+1));
        const V3 positive=v3(d->xaxis+3*j);
        const V3 h=scale(-1.,F);
        auto torque=[&](V3 p){return dot3(positive,minus(cross(minus(x,p),h),spin));};
        const double root=torque(A);
        const int tip=m->jnt_bodyid[j+1],prox=m->jnt_bodyid[j];
        const V3 C=v3(d->site_xpos+3*m->eq_obj1id[k]),D=v3(d->xpos+3*m->jnt_bodyid[rods[k]]);
        const auto cd=minus(C,D);
        const double denom=dot3(positive,cross(minus(C,B),cd));
        if(std::abs(denom)<1.e-9)throw std::runtime_error("singular four-bar");
        const double gamma=-dot3(positive,cross(minus(C,A),cd))/denom;
        double work=0.;
        if(id==tip)work=-(root+gamma*torque(B));
        else if(id==prox)work=-root;
        else if(id==m->jnt_bodyid[rods[k]]){
            const double ratio=dot3(positive,cross(cd,plus(cross(positive,minus(B,A)),scale(1.+gamma,cross(positive,minus(C,B))))))/dot3(cd,cd);
            work=-ratio*torque(D);
        }else throw std::runtime_error("unexpected K contact link");
        const double height=dot3(axis,rel);
        const double radius=mju_norm3(cross(axis,rel).data());
        const auto* g=mj_id2name(m,mjOBJ_GEOM,hand_geom);
        double* r=values[k];
        r[0]+=normal*(g&&std::strstr(g,"_pad_")?1.:0.);
        r[1]+=normal*radius;
        r[2]+=normal*height;
        r[3]+=dot3(axis,F);
        r[4]-=root*.001;
        r[5]+=work*.001;
        if(ring){
            r[6]+=.001*dot3(axis,plus(cross(rel,F),spin));
            auto* a=ring_split[k];
            const auto normal_dir=scale(c.geom[0]==hand_geom?1.:-1.,v3(c.frame));
            const auto Fn=scale(normal,normal_dir),Ft=minus(F,Fn);
            if(std::abs(dot3(normal_dir,Ft))>1.e-8*(normal+1.))throw std::runtime_error("force frame");
            a[0]+=dot3(axis,Fn);
            a[1]+=dot3(axis,Ft);
            a[2]+=.001*dot3(axis,cross(rel,Fn));
            a[3]+=.001*dot3(axis,plus(cross(rel,Ft),spin));
            a[4]+=mju_norm3(Ft.data());
            a[5]+=normal*c.friction[0];
            a[6]+=normal*height*height;
            a[7]+=1.;
        }
        // Relative point velocity from body spatial velocities; angular part in rad/s.
        double v[6];V3 velocity{};
        for(int p:{id,m->geom_bodyid[c.geom[c.geom[0]==hand_geom?1:0]]}){
            mj_objectVelocity(m,d,mjOBJ_BODY,p,v,0);
            auto w=plus(v3(v+3),cross(v3(v),minus(x,v3(d->xipos+p*3))));
            velocity=plus(velocity,scale(p==id?1.:-1.,w));
        }
        auto n=v3(c.frame);
        auto slip=minus(velocity,scale(dot3(n,velocity),n));
        r[7]+=mju_norm3(slip.data())*normal;
        r[8]+=.001*dot3(slip,F);
    }
    void write(FILE* f,FILE* split,const mjData*d){
        float z[30]{},side[24]{};
        for(int i=0;i<3;i++)for(int j=0;j<8;j++)side[8*i+j]=ring_split[i][j];
        if(std::fwrite(side,sizeof(side),1,split)!=1)throw std::runtime_error("force components");
        for(int i=0;i<3;i++)for(int j=0;j<9;j++)z[9*i+j]=values[i][j];
        z[27]=1.e-6*d->actuator_force[7];z[28]=d->qvel[7];z[29]=d->qpos[7]-d->qpos[16];
        if(std::fwrite(z,sizeof(z),1,f)!=1)throw std::runtime_error("pressure trace");
    }
};
}
