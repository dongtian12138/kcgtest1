// Only for the single-process trial runner. Before MuJoCo's built-in
// convex tests, reject a pilot/wall pair only if a proven supporting plane
// in the socket frame separates every vertex by more than both margins.
#pragma once
#include <mujoco/mujoco.h>
#include <array>
#include <cmath>
#include <string>
#include <vector>
#include <algorithm>
namespace separating {
struct Cylinder {
    struct Normal {double x=0,y=0,r=-1;};
    std::vector<Normal> planes;
    const mjModel *model=nullptr;
    const mjData *data=nullptr;
    int pilot=-1,shell=-1;
    double radius=0.,front=1.e6,back=-1.e6;
    double x=0.,y=0.,u=0.,v=0.,time_stamp=-1.;
    unsigned long long all=0,pass=0,hit=0;
    using Point=std::array<double,3>;
    std::vector<Point> samples(int id) {
        if(model->geom_type[id]!=mjGEOM_MESH)return {};
        int k=model->geom_dataid[id];
        auto* q=model->geom_quat+4*id;
        auto* p=model->geom_pos+3*id;
        std::vector<Point> out;
        for(int i=0;i<model->mesh_vertnum[k];++i){
            const auto *z=model->mesh_vert+3*(model->mesh_vertadr[k]+i);
            Point a{z[0],z[1],z[2]},b{};
            mju_rotVecQuat(b.data(),a.data(),q);
            mju_addTo3(b.data(),p);
            out.push_back(b);
        }
        return out;
    }
    bool init(const mjModel* m,const mjData* d){
        if(m->opt.integrator==mjINT_RK4 || mjcb_contactfilter || m->opt.enableflags || d->threadpool || m->npair)return false;
        model=m;data=d;
        pilot=mj_name2id(m,mjOBJ_GEOM,"pilot");
        shell=mj_name2id(m,mjOBJ_BODY,"socket");
        if(pilot<0||shell<0)return false;
        for(auto z:samples(pilot)){
            radius=std::max(radius,std::hypot(z[0],z[1]));
            front=std::min(front,z[2]);back=std::max(back,z[2]);
        }
        if(radius<=0.)return false;
        planes.resize(m->ngeom);
        for(int i=0;i<m->ngeom;i++){
            if(m->geom_bodyid[i]!=shell)continue;
            auto f=samples(i);
            if(!f.size())continue;
            double a=0.,b=0.;
            for(auto z:f){a+=z[0];b+=z[1];}
            double norm=std::hypot(a,b);
            if(norm<1.e-8)continue;
            a/=norm;b/=norm;
            double lower=1e6;
            for(auto z:f)lower=std::min(lower,a*z[0]+b*z[1]);
            // Any positive projection works. Use the largest verified support from
            // the centre-to-segment directions to avoid bias from tessellation.
            for(auto z:f)for(auto w:f){
                double i1=w[0]-z[0],i2=w[1]-z[1];
                double d=std::hypot(i1,i2);if(d<1.e-7)continue;
                double c=i2/d,e=-i1/d;
                if(c*z[0]+e*z[1]<lower)continue;
                double low=1e6;
                for(auto t:f)low=std::min(low,c*t[0]+e*t[1]);
                if(low>lower){lower=low;a=c;b=e;}
            }
            planes[i]={a,b,lower-radius-std::max(0.,m->geom_margin[pilot])-std::max(0.,m->geom_margin[i])-1.e-5};
        }
        return true;
    }
    void update(){
        time_stamp=data->time;
        const auto *s=data->xmat+9*shell;
        const auto h=model->geom_bodyid[pilot];
        const auto* q=data->xmat+9*h;
        Point p{},r{},n{q[2],q[5],q[8]};
        mju_sub3(p.data(),data->xpos+3*h,data->xpos+3*shell);
        mju_mulMatTVec3(r.data(),s,p.data());x=r[0];y=r[1];
        mju_mulMatTVec3(r.data(),s,n.data());u=r[0];v=r[1];
    }
    inline static thread_local Cylinder* active=nullptr;
    static int filter(const mjModel*m,mjData*d,int a,int b) {
        if(!(m->geom_contype[a]&m->geom_conaffinity[b])&&!(m->geom_contype[b]&m->geom_conaffinity[a]))return 1;
        auto* h=active;
        if(!h||m!=h->model||d!=h->data)return 0;
        h->all++;
        if(a!=h->pilot && b!=h->pilot)return 0;
        int i=a==h->pilot?b:a;
        if(m->geom_bodyid[i]!=h->shell)return 0;
        // The caller updates after mj_kinematics. Legacy tail loops have
        // one position computation per tick and might not call update.
        // A stale cache is never admitted to the screening test.
        if(h->time_stamp!=d->time) return 0;
        auto w=h->planes[i];
        if(w.r<=0.)return 0;
        double axial=w.x*h->u+w.y*h->v;
        double high=w.x*h->x+w.y*h->y+std::max(h->front*axial,h->back*axial);
        h->pass++;
        if(!(high<w.r))return 0;
        ++h->hit;return 1;
    }
    struct Scoped {
        Cylinder& H;bool used;
        explicit Scoped(Cylinder& h,const mjModel*m,const mjData*d,bool ask):H(h),used(ask&&h.init(m,d)){
            if(used){active=&h;mjcb_contactfilter=Cylinder::filter;}
        }
        ~Scoped(){
            if(used){mjcb_contactfilter=nullptr;active=nullptr;}
        }
    };
};
}
