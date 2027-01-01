// Distance between a line segment and a triangulated surface. Geometry is
// local to a CAD body, in mm. AABB pruning has no assumed preferred axis.
// Geometry data are immutable. Caches below are lower bounds by Lipschitz
// continuity of distance, invalidated after enough endpoint motion.
#pragma once
#include <array>
#include <vector>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <algorithm>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <sys/mman.h>
namespace strand {
using Pt=std::array<double,3>;
inline Pt add(Pt x,Pt y){return {x[0]+y[0],x[1]+y[1],x[2]+y[2]};}
inline Pt sub(Pt x,Pt y){return {x[0]-y[0],x[1]-y[1],x[2]-y[2]};}
inline Pt times(double a,Pt x){return {a*x[0],a*x[1],a*x[2]};}
inline double inner(Pt x,Pt y){return x[0]*y[0]+x[1]*y[1]+x[2]*y[2];}
inline Pt outer(Pt x,Pt y){return {x[1]*y[2]-x[2]*y[1],x[2]*y[0]-x[0]*y[2],x[0]*y[1]-x[1]*y[0]};}
inline double sq(Pt x){return inner(x,x);}
inline double limit(double v){return std::max(0.,std::min(1.,v));}
inline double maximum(double a,double b){return a>b?a:b;}
struct Face {Pt a,b,c;};
struct Box {
    Pt lo{1.e10,1.e10,1.e10},hi{-1.e10,-1.e10,-1.e10};
    int left=-1,right=-1,index=0,count=0;
    void include(Pt p){
        for(int i=0;i<3;++i){lo[i]=std::min(lo[i],p[i]);hi[i]=std::max(hi[i],p[i]);}
    }
    double distance2(const Box& b)const{
        double d=0.;
        for(int j=0;j<3;++j){
            double q=maximum(0.,maximum(lo[j]-b.hi[j],b.lo[j]-hi[j]));d+=q*q;
        }
        return d;
    }
};
struct Hit {
    double dd, s=0.;Pt point{},surface{};int face=-1;
    explicit Hit(double d=1.e10):dd(d*d){}
    void update(Pt p,Pt q,double t,int id){
        const double d=sq(sub(p,q));
        if(d<dd){dd=d;point=p;surface=q;s=t;face=id;}
    }
};
inline void edge(Pt p,Pt u,double u2,Pt q,Pt e,int id,Hit& h){
    Pt w=sub(p,q);
    double vv=sq(e),b=inner(u,e),d=inner(u,w),f=inner(e,w),s,t;
    if(vv<1.e-24){s=limit(-d/u2);t=0.;}
    else{
        // Cross product avoids cancellation for nearly parallel segments.
        double det=sq(outer(u,e));
        s=det>1.e-21*u2*vv?limit(inner(outer(e,w),outer(u,e))/det):0.;
        t=(b*s+f)/vv;
        if(t<0.){t=0.;s=limit(-d/u2);}
        else if(t>1.){t=1.;s=limit((b-d)/u2);}
    }
    h.update(add(p,times(s,u)),add(q,times(t,e)),s,id);
}
struct Axis {
    Pt p,q,u;Box box;double uu;
    Axis(Pt a,Pt b):p(a),q(b),u(sub(b,a)),uu(sq(u)){
        box.include(a);box.include(b);
        if(!(uu>1.e-20))throw std::runtime_error("zero-length capsule");
    }
    void against(const Face& t,int id,Hit& h)const{
        const Pt ab=sub(t.b,t.a),bc=sub(t.c,t.b),ca=sub(t.a,t.c),n=outer(ab,bc);
        double n2=sq(n);
        if(n2>1.e-24){
            const double v0=inner(sub(p,t.a),n),v1=inner(sub(q,t.a),n);
            if(v0*v1>0. && std::min(v0*v0,v1*v1)>n2*h.dd)return;
            // End-face, or interior-face closest point if the segment
            // intersects the plane inside the triangle.
            const double s=v0==v1?0.:limit(v0/(v0-v1));
            const Pt x=add(p,times(s,u));
            const double tol=-1.e-12*n2;
            if(inner(outer(ab,sub(x,t.a)),n)>=tol && inner(outer(bc,sub(x,t.b)),n)>=tol && inner(outer(ca,sub(x,t.c)),n)>=tol){
                h.update(x,sub(x,times(inner(sub(x,t.a),n)/n2,n)),s,id);return;
            }
        }
        edge(p,u,uu,t.a,ab,id,h);
        edge(p,u,uu,t.b,bc,id,h);
        edge(p,u,uu,t.c,ca,id,h);
    }
};
struct Geometry {
    const Face* faces=nullptr;const Box* boxes=nullptr;
    void check(int id,const Axis& a,Hit& hit)const{
        const Box& b=boxes[id];
        if(b.count){
            for(int j=b.index;j<b.index+b.count;++j)a.against(faces[j],j,hit);
            return;
        }
        int k=b.left,l=b.right;
        double d=a.box.distance2(boxes[k]), e=a.box.distance2(boxes[l]);
        if(d>e){std::swap(d,e);std::swap(k,l);}
        if(d<=hit.dd+1.e-10)check(k,a,hit);
        if(e<=hit.dd+1.e-10)check(l,a,hit);
    }
};
constexpr int parts=13;
constexpr uint64_t marker=0x5233324e45415203ULL;
struct Surfaces {
    size_t bytes;void* block;Geometry link[parts];
    explicit Surfaces(const char* path) {
        if(!path)throw std::runtime_error("missing cable-contact geometry");
        int f=::open(path,O_RDONLY);struct stat st{};
        if(f<0 || fstat(f,&st))throw std::runtime_error("cable-contact cache");
        bytes=st.st_size;block=mmap(nullptr,bytes,PROT_READ,MAP_SHARED,f,0);close(f);
        if(block==MAP_FAILED||bytes<8*(1+2*parts))throw std::runtime_error("cable-contact map");
        const uint64_t* s=static_cast<const uint64_t*>(block);
        if(*s++!=marker)throw std::runtime_error("cable-contact version");
        for(int k=0;k<parts;++k){
            uint64_t n=*s++,m=*s++;
            if(!n||!m||n>3000000||m>3000000)throw std::runtime_error("cable-contact surface shape");
            link[k].faces=reinterpret_cast<const Face*>(s);
            link[k].boxes=reinterpret_cast<const Box*>(link[k].faces+n);
            s=reinterpret_cast<const uint64_t*>(link[k].boxes+m);
            if((size_t)(reinterpret_cast<const char*>(s)-static_cast<const char*>(block))>bytes)throw std::runtime_error("short cable-contact file");
        }
        if(reinterpret_cast<const char*>(s)!=static_cast<const char*>(block)+bytes)throw std::runtime_error("bad cable-contact file length");
    }
    Surfaces(const Surfaces&)=delete;
    ~Surfaces(){munmap(block,bytes);}
};
inline const Surfaces& data(const char* path){
    static const Surfaces surface(path);
    return surface;
}
struct Safe {
    Pt a{},b{};double d=0.;
    Hit query(const Geometry& m,Pt p,Pt q,double radius,double range,bool caching){
        const double near=radius+range;
        if(caching && d>near && maximum(sq(sub(a,p)),sq(sub(b,q)))<(d-near)*(d-near))return Hit(near);
        Axis f(p,q);
        double lo=f.box.distance2(m.boxes[0]);
        if(lo>near*near+1.e-9){
            if(caching){d=std::sqrt(lo)-1.e-7;a=p;b=q;}
            return Hit(near);
        }
        Hit h(near+(caching?3.:0.));m.check(0,f,h);
        if(caching){d=std::sqrt(h.dd)-1.e-7;a=p;b=q;}
        return h;
    }
};
} // namespace strand
