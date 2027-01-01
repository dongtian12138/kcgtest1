// Euclidean separation of finite convex meshes. Maintain an upper bound
// using an actual convex combination of vertex differences. A supporting
// plane gives an independent lower bound. Do not infer overlap from a
// single zero distance or from a plane extended past the mounting flange.
#pragma once
#include <array>
#include <cmath>
#include <vector>
namespace geometry {
struct V {
    double x,y,z;
    V operator+(V b)const{return {x+b.x,y+b.y,z+b.z};}
    V operator-(V b)const{return {x-b.x,y-b.y,z-b.z};}
    V operator*(double t)const{return {x*t,y*t,z*t};}
    double dot(V b)const{return x*b.x+y*b.y+z*b.z;}
    double sq()const{return dot(*this);}
    V cross(V b)const{return {y*b.z-z*b.y,z*b.x-x*b.z,x*b.y-y*b.x};}
};
using Points=std::vector<V>;
inline void vertices(const mjModel* m, const mjData* d,int i,Points& out) {
    const int k=m->geom_dataid[i],n=m->mesh_vertnum[k];
    const auto R=d->geom_xmat+9*i,a=d->geom_xpos+3*i;
    out.resize(n);
    for(int j=0;j<n;j++){
        const auto p=m->mesh_vert+3*(m->mesh_vertadr[k]+j);
        out[j]={a[0]+R[0]*p[0]+R[1]*p[1]+R[2]*p[2],
                a[1]+R[3]*p[0]+R[4]*p[1]+R[5]*p[2],
                a[2]+R[6]*p[0]+R[7]*p[1]+R[8]*p[2]};
    }
}
inline V minimum(const Points& a,V n){
    double best=n.dot(a[0]);int loc=0;
    for(int i=1;i<(int)a.size();i++){
        const double v=n.dot(a[i]);
        if(v<best){best=v;loc=i;}
    }
    return a[loc];
}
struct Hull {
    int n;
    V w[4],nearest;
    // Nearest point to the origin on a simplex. Enumerate the finite
    // faces of its boundary, rejecting extrapolated barycentric weights.
    void reduce(){
        if(n==4){
            V a=w[0],u=w[1]-a,v=w[2]-a,r=w[3]-a;
            double det=u.dot(v.cross(r));
            if(std::abs(det)>1.e-18){
                double x=-a.dot(v.cross(r))/det;
                double y=-a.dot(r.cross(u))/det;
                double z=-a.dot(u.cross(v))/det;
                if(x>=0&&y>=0&&z>=0&&x+y+z<=1.){
                    nearest=a+(u*x+v*y+r*z);return;
                }
            }
        }
        double best=w[0].sq();int mask=1;
        nearest=w[0];
        auto consider=[&](V p,int f){if(p.sq()<best){best=p.sq();nearest=p;mask=f;}};
        for(int i=0;i<n;i++){
            const auto a=w[i];
            consider(a,1<<i);
            for(int j=0;j<i;j++){
                const auto u=w[j]-a;
                int ij=(1<<i)|(1<<j);
                if(u.sq()==0.)continue;
                double x=-a.dot(u)/u.sq();
                if(x>0&&x<1)consider(a+u*x,ij);
                for(int k=0;k<j;k++){
                    const auto v=w[k]-a,normal=u.cross(v);
                    const double denom=normal.sq();
                    if(denom==0.)continue;
                    const double s=normal.dot(v.cross(a))/denom;
                    const double t=normal.dot(a.cross(u))/denom;
                    if(s>0&&t>0&&s+t<1.)consider(a+u*s+v*t,ij|(1<<k));
                }
            }
        }
        int keep=0;
        for(int i=0;i<n;i++)if(mask&(1<<i))w[keep++]=w[i];
        n=keep;
    }
};
struct Bounds {double lower,upper;};
inline Bounds separation(const Points& a,const Points& b,double cutoff){
    Hull h{};h.n=1;h.w[0]=h.nearest=a[0]-b[0];
    double lower=0.;
    for(int step=0;step<80;step++){
        double size=std::sqrt(h.nearest.sq());
        if(size<1.e-9 || h.n==4)return {lower,size};
        V direction=h.nearest*(1./size);
        V add=minimum(a,direction)-minimum(b,direction*(-1.));
        lower=std::max(lower,add.dot(direction));
        if(lower>cutoff+1.e-9||size-lower<1.e-8)return {lower,size};
        h.w[h.n++]=add;h.reduce();
    }
    return {lower,std::sqrt(h.nearest.sq())};
}
}
