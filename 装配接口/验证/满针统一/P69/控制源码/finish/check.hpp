#pragma once
// A separate geometric audit. Test all face pairs using separating axes
// and plane sections, without the support, convexity or signed-gap tests
// used by the contact generator. Millimetres. Snapshot k PRECEDES step k.
#include "surface.hpp"
#include <mujoco/mujoco.h>
#include <iostream>
#include <string>
#include <cstring>
namespace sheets {
using namespace threaded;
constexpr double eps=2.e-10;
struct T {
    V a,b,c,n;
    bool outside(const T &o,double m) const {
        const double v=n.dot(o.a-a);
        if (v>m) return n.dot(o.b-a)>m && n.dot(o.c-a)>m;
        if (v< -m) return n.dot(o.b-a)< -m && n.dot(o.c-a)< -m;
        return false;
    }
    bool side(V x,V y,const T&o,double m)const{
        const auto u=(y-x).cross(n);
        double v=min(u.dot(o.a-x),min(u.dot(o.b-x),u.dot(o.c-x)));
        return (v>0. && v*v>m*m*u.norm2());
    }
    bool away(const T&o,double m)const {
        return side(a,b,o,m)||side(b,c,o,m)||side(c,a,o,m);
    }
};
// Distance traveled across the plane through the triangle by a z rotation
// depends on the tangential component of its normal. Maxima on a triangle
// are attained at its corners. All other rigid motion is separately bounded.
inline double tangent(const T&t){
    auto g=[&](V p){return std::abs(t.n.y*p.x-t.n.x*p.y);};
    return std::max({g(t.a),g(t.b),g(t.c)});
}
struct Envelope {
    double limit,angle,rem;
    static constexpr double share=.21;
    explicit Envelope(double r,double rad):
        limit(r),angle((1.-share)*r/rad),rem(share*r+.5*angle*angle*rad){}
    bool valid(const Xform &x, const Xform &y, double radius)const{
        V i{x.x.x,x.y.x,x.z.x},j{y.x.x,y.y.x,y.z.x},k{y.x.y,y.y.y,y.z.y};
        double c=i.dot(j),s=i.dot(k),h=std::hypot(c,s);
        if(!(h>1.e-5))return false;
        c/=h;s/=h;
        if((c-1.)*(c-1.)+s*s>angle*angle)return false;
        auto rot=[&](V v){return V{c*v.x-s*v.y,s*v.x+c*v.y,v.z};};
        Xform u{rot(x.x),rot(x.y),rot(x.z),rot(x.p)};
        return u.bound(y,radius)<=share*limit;
    }
};
// Separating line projected on a pair of edge normals. One value on
// each edge is sufficient. A rejected interval has a fixed separating
// plane at the sample, with more clearance than the entire swept radius.
inline bool split(V x,V y,V a,V b,V u,V v,double r){
    auto z=(y-x).cross(b-a);
    double q=z.dot(a-x);
    const double l=min(0.,z.dot(u-x)), h=max(0.,z.dot(u-x));
    const double o=z.dot(v-x);
    double gap=max(min(q,o)-h,l-max(q,o));
    return gap>0. && gap*gap>r*r*z.norm2();
}
inline bool orthogonal(V x,V y,V z,const T&B,double r){
    return split(x,y,B.a,B.b,z,B.c,r)||split(x,y,B.b,B.c,z,B.a,r)||split(x,y,B.c,B.a,z,B.b,r);
}
bool close(const T&A,const T&B,double r) {
    if(A.outside(B,r)||B.outside(A,r)||A.away(B,r)||B.away(A,r))return false;
    if(orthogonal(A.a,A.b,A.c,B,r)||orthogonal(A.b,A.c,A.a,B,r)||orthogonal(A.c,A.a,A.b,B,r))return false;
    return true;
}
struct Cut {
    double lo=1.e9,hi=-1.e9;
    bool slice(const T& t,const T& p,V u) {
        V a[]={t.a,t.b,t.c};
        double v[]={p.n.dot(a[0]-p.a),p.n.dot(a[1]-p.a),p.n.dot(a[2]-p.a)};
        if (!(min(v[0],min(v[1],v[2]))< -eps && max(v[0],max(v[1],v[2]))>eps)) return false;
        for (int i=0;i<3;i++){
            int j=(i+1)%3;
            if((v[i]>0)==(v[j]>0))continue;
            double b=u.dot(a[i]+(a[j]-a[i])*(v[i]/(v[i]-v[j])));
            lo=min(lo,b);hi=max(hi,b);
        }
        return lo<=hi;
    }
};
double length(const T& a,const T& b) {
    auto v=a.n.cross(b.n);double w=v.norm2();
    if(w<1.e-22)return 0.;
    v=v*(1./std::sqrt(w));
    Cut u,q;
    if(!u.slice(a,b,v)||!q.slice(b,a,v))return 0.;
    return max(0.,min(u.hi,q.hi)-max(u.lo,q.lo));
}
struct Id {int i,j;};
struct Result { double pairs,proper,length,ia,ib; };
struct Audit {
    Mesh A,B;
    j35parallel::Query other_check;
    std::vector<T> fixed;
    std::vector<double> slopes;
    Scene::Index tree;
    struct Level { Xform base;std::vector<Id> ids;bool used=false;};
    Level layers[4];
    std::vector<V> at;
    std::vector<size_t> tags;
    size_t epoch=0;
    const Xform *F=nullptr;
    void init(const char* file) {
        std::ifstream f(file,std::ios::binary);A.read(f);B.read(f);
        if(f.peek()!=EOF)throw std::runtime_error("tail");
        for(int k=0;k<int(B.f.size());k++){
            const auto &q=B.f[k];
            fixed.push_back({B.p[q.i[0]],B.p[q.i[1]],B.p[q.i[2]],q.n});
            tree.f.push_back({q.box,k});slopes.push_back(tangent(fixed.back()));
        }
        tree.build(0,tree.f.size());at.resize(A.p.size());tags.assign(A.p.size(),0);
    }
    inline V moving(int k){
        if(tags[k]!=epoch){at[k]=F->map(A.p[k]);tags[k]=epoch;}
        return at[k];
    }
    inline T triangle(int j){
        auto& a=A.f[j];
        return T{moving(a.i[0]),moving(a.i[1]),moving(a.i[2]),F->rot(a.n)};
    }
    // Assume a future intersection: some point q of the current A will move
    // to b of B. Write b = Rz(phi)*q + e, |e| <= share*R. Then q = Rz(-phi)*b
    // + e', |e'|<=share*R. The two fixed plane bounds use these two directions.
    // |sin(phi)| <= angle, 1-cos(phi) <= angle^2/2. The search radius never
    // assumes an ideal screw motion or a particular direction of progress.
    inline bool near(const T&a,double m,int j,const Envelope& e)const{
        const auto&b=fixed[j];
        if(b.outside(a,e.rem+e.angle*slopes[j]+eps) || a.outside(b,m+eps))return false;
        return !a.away(b,e.limit+eps)&&!b.away(a,e.limit+eps);
    }
    void full(Level& dst, const Envelope &e) {
        double r=e.limit+eps;
        V R{r,r,r};
        for(int i=0;i<int(A.f.size());i++){
            const auto a=triangle(i);
            const double m=e.rem+e.angle*tangent(a);
            Box q;
            q.add(a.a);q.add(a.b);q.add(a.c);
            q.lo=q.lo-R;q.hi=q.hi+R;
            tree.query(q,0,[&](int j){
                if(near(a,m,j,e))dst.ids.push_back({i,j});
            });
        }
    }
    Result scan(const Xform& f){
        ++epoch;F=&f;
        constexpr double reach[]={.18,.025,.0035,.00048};
        bool changed=false;
        for(int k=0;k<4;k++){
            auto& dst=layers[k];auto R=reach[k];
            auto env=[&](const Xform &p){return Envelope(R,std::max(B.radius,A.radius+std::hypot(p.p.x,p.p.y)));};
            if(changed||!dst.used||!env(dst.base).valid(dst.base,f,A.radius)){
                auto e=env(f);
                dst.base=f;dst.ids.clear();dst.used=changed=true;
                if(k==0)full(dst,e);
                else {
                    int last=-1; T a;double m=0.;
                    for(auto u:layers[k-1].ids){
                        if(last!=u.i){a=triangle(last=u.i);m=e.rem+e.angle*tangent(a);}
                        if(near(a,m,u.j,e))dst.ids.push_back(u);
                    }
                }
            }
        }
        Result out{0.,0.,0.,-1.,-1.};
        const auto& candidates=layers[3].ids;
        if(candidates.size()>=512){
            other_check.scan(1,A,B,f,candidates,nullptr);
            for(const auto& b:other_check.blocks){
                out.pairs+=b.count;out.proper+=b.extra;
                if(b.value>out.length){
                    auto u=candidates[b.idx];out.length=b.value;out.ia=u.i;out.ib=u.j;
                }
            }
            return out;
        }
        for(auto u:layers[3].ids) {
            auto a=triangle(u.i);
            const auto& b=fixed[u.j];
            if(!close(a,b,eps))continue;
            ++out.pairs;double len=length(a,b);
            if(len>eps)++out.proper;
            if(len>out.length){out.length=len;out.ia=u.i;out.ib=u.j;}
        }
        return out;
    }
};
}
