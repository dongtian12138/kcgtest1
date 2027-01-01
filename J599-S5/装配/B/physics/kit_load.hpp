// Physical acquisition, no command generation. RNE internal wrenches are
// transported to the origin A in the finger frame. Gauge stress uses
// the elastic contribution, excluding modal damping and the overload stop.
#pragma once
#include "kit.hpp"
#include "kit_constants.hpp"
#include <array>
#include <cstdio>
#include <cmath>
namespace kit {
struct Reading{
    double w[6]{},eps[4]{},volts=0.,moment=0.,total=0.,elastic=0.,bar=0.,misfit=0.;
};
inline double bridge(const double* e){
    // One admissible arrangement. Left high/low P1,P2, right high/low P4,P3.
    const double a=350.*(1.+2.*e[0]),b=350.*(1.+2.*e[1]),c=350.*(1.+2.*e[3]),d=350.*(1.+2.*e[2]);
    return 5.*(b/(a+b)-d/(c+d));
}
inline void project(int k,Reading& r){
    for(int j=0;j<4;j++)r.eps[j]=mju_dot(strain[k][j],r.w,6);
    r.volts=bridge(r.eps);r.moment=r.volts/reference[k];
}
inline Reading sense(const mjModel* m,const mjData*d,int k) {
    Reading o;
    const int b=carriers[k];const double *w=d->cfrc_int+6*b,*C=d->subtree_com+3*m->body_rootid[b],*A=d->xpos+3*b;
    double r[3],M[3],Q[9];
    mju_sub3(r,C,A);mju_cross(M,r,w+3);mju_addTo3(M,w);
    mju_mulMatMat(Q,d->xmat+9*b,&triad[k][0][0],3,3,3);
    mju_mulMatTVec3(o.w,Q,w+3);mju_mulMatTVec3(o.w+3,Q,M);
    for(double& a:o.w)a*=-.001;
    double change[3];mju_cross(change,pivot[k],o.w);
    o.total=(o.w[5]-change[2])*.001;
    o.elastic=prebend[k]*stiff[k];
    // Exact constrained rotation about CAD axis. Do not feed the reaction
    // of either mechanical stop or numerical damping into the sensing beams.
    o.w[5]=1000.*o.elastic+change[2];
    project(k,o);
    // The signed component of the rod reaction along D->C is a diagnostic.
    const int bi=m->jnt_bodyid[rods[k]],ci=3*m->eq_obj1id[k],di=3*m->eq_obj2id[k];
    double u[3];mju_sub3(u,d->site_xpos+ci,d->xpos+3*bi);mju_normalize3(u);
    o.bar=-.001*mju_dot3(u,d->cfrc_int+6*bi+3);
    o.misfit=mju_dist3(d->site_xpos+ci,d->site_xpos+di);
    return o;
}
struct Monitor{
    FILE* raw=nullptr;
    Monitor(){
        if(const char* base=std::getenv("F_LOAD")){
            auto filename=std::string(base)+".hand";
            raw=std::fopen(filename.c_str(),"ab");if(!raw)throw std::runtime_error("K measurement output");
        }
    }
    ~Monitor(){if(raw)std::fclose(raw);}
    Monitor(const Monitor&)=delete;
    void record(const mjModel* m,const mjData*d){
        if(!raw)return;
        float y[54]{};
        for(int k=0;k<3;k++){
            auto a=sense(m,d,k);auto p=y+18*k;
            for(int j=0;j<6;j++)p[j]=a.w[j];
            for(int j=0;j<4;j++)p[j+6]=1.e6*a.eps[j];
            p[10]=a.moment;p[11]=a.volts*1000.;p[12]=a.bar;p[13]=a.misfit*1000.;
            p[14]=prebend[k];p[15]=prevel[k];p[16]=a.total;p[17]=preomega[k];
        }
        if(std::fwrite(y,sizeof(y),1,raw)!=1)throw std::runtime_error("K write error");
    }
};
}
