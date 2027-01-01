// Offline kinematics only. Enclose intervening integration samples by
// displacement from each retained anchor, with separate link/cable bounds.
#include <mujoco/mujoco.h>
#include <algorithm>
#include <array>
#include <cmath>
namespace verify {
struct Pose {
    double x[3],R[9];
    static Pose get(const mjData* d,int j) {
        Pose u{};std::copy_n(d->xpos+3*j,3,u.x);
        std::copy_n(d->xmat+9*j,9,u.R);
        return u;
    }
    Pose local(const Pose& s) const {
        Pose v;
        double p[3];mju_sub3(p,s.x,x);
        mju_mulMatTVec3(v.x,R,p);mju_mulMatTMat(v.R,R,s.R,3,3,3);
        return v;
    }
    double movement(const Pose& base,double r) const {
        // Both rotation matrices are orthogonal. Their difference has
        // singular values (a,a,0); operator norm is Frobenius/sqrt(2).
        double q=0.;
        for(int j=0;j<9;j++){const double f=R[j]-base.R[j];q+=f*f;}
        return mju_dist3(x,base.x)+r*std::sqrt(q*.5);
    }
};
constexpr int D=21+22+13+13;
using Cloud=std::array<Pose,D>;
}
extern "C" long spans(const mjModel* m,mjData* d,const double* data,long count,
                 const double* radii,const double* tolerance,double seconds,long* rows,double* errors) {
    using namespace verify;
    if(m->nq!=30||m->nbody!=27||count<=0)return -1;
    Cloud start,now;
    std::array<double,D> change;
    double stamp=0.;
    long next=0;
    for(long i=0;i<count;i++){
        auto p=data+31*i;
        std::copy_n(p+1,30,d->qpos);
        mj_kinematics(m,d);
        const auto tool=Pose::get(d,25);
        const auto ring=Pose::get(d,26);
        constexpr int bodies[]={0,2,3,4,5,6,7,8,9,11,12,13,16,17,20,21,22,14,18,23,15};
        now[42]=tool;
        for(int j=0;j<21;j++){
            now[j]=Pose::get(d,bodies[j]);
            now[21+j]=now[j].local(tool);
            if(j>=8){
                now[43+j-8]=tool.local(now[j]);
                now[56+j-8]=ring.local(now[j]);
            }
        }
        bool add=i==0||p[0]-stamp>=seconds||i+1==count;
        if(!add)for(int j=0;j<D;j++){
            change[j]=now[j].movement(start[j],radii[j]);
            if(change[j]>tolerance[j]){add=true;break;}
        }
        if(add){
            rows[next++]=i;
            stamp=p[0];start=now;
        }else{
            for(int j=0;j<D;j++)errors[j]=std::max(errors[j],change[j]);
        }
    }
    return next;
}
