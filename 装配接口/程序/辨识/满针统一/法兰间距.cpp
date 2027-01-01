// Offline only. Read recorded poses, update the rigid transforms, then use
// bounded closest points, plus the original engine for penetration.
// No callback, forward dynamics, step, force or control update.
#include <mujoco/mujoco.h>
#include <cmath>
#include <algorithm>
#include <vector>
#include "有限面间隙.hpp"
namespace {
struct Box { double x[3],r[3]; };
Box place(const mjModel* m,mjData* d,int i) {
    auto p=d->geom_xpos+3*i,R=d->geom_xmat+9*i;
    mj_local2Global(d,p,R,m->geom_pos+3*i,m->geom_quat+4*i,m->geom_bodyid[i],m->geom_sameframe[i]);
    const auto b=m->geom_aabb+6*i;
    Box box{};
    for(int k=0;k<3;k++){
        box.x[k]=p[k];
        for(int j=0;j<3;j++){
            box.x[k]+=R[3*k+j]*b[j];
            box.r[k]+=std::abs(R[3*k+j])*b[3+j];
        }
    }
    return box;
}
bool possible(const Box& a,const Box& b,double bound){
    for(int u : {2,0,1})
        if(std::abs(a.x[u]-b.x[u])>a.r[u]+b.r[u]+std::max(0.,bound)+1.e-5)return false;
    return true;
}
}
extern "C" int distances(const mjModel* m,mjData* d,int n,const double* positions,
                         int np,const int* plates,int nh,const int* hand,
                         double maximum,double* result) {
    if(n<1||np<1||nh<3||m->nq!=30||maximum<=0.)return -1;
    std::vector<Box> fixed(np);
    for(int i=0;i<np;++i)fixed[i]=place(m,d,plates[i]);
    std::vector<geometry::Points> vertex(np);
    for(int i=0;i<np;i++)geometry::vertices(m,d,plates[i],vertex[i]);
    geometry::Points live;
    int calls=0;
    for(int k=0;k<n;k++){
        mju_copy(d->qpos,positions+k*m->nq,m->nq);mj_kinematics(m,d);
        auto row=result+9*k;
        for(int j=0;j<3;j++){row[3*j]=maximum;row[3*j+1]=row[3*j+2]=-1;}
        for(int j=0;j<nh;j++){
            const int geom=hand[2*j+1];auto out=row+3*hand[2*j];
            Box curr=place(m,d,geom);bool ready=false;
            for(int i=0;i<np;++i){
                if(!possible(fixed[i],curr,out[0]))continue;
                if(!ready){geometry::vertices(m,d,geom,live);ready=true;}
                auto gap=geometry::separation(vertex[i],live,std::max(0.,out[0]));
                if(gap.lower>std::max(0.,out[0])+1.e-9)continue;
                if(std::abs(gap.upper-gap.lower)>2.e-7)return -3;
                double f=gap.upper;
                if(f<=2.e-7){
                    const double signed_depth=mj_geomDistance(m,d,plates[i],geom,maximum,nullptr);
                    f=std::min(f,signed_depth);
                }
                if(!std::isfinite(f))return -2;
                ++calls;
                if(f<out[0]){out[0]=f;out[1]=plates[i];out[2]=geom;}
            }
        }
    }
    return calls;
}
