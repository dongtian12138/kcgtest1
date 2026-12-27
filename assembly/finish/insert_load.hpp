// Compliant interface profiles derived in mm from the assembly asset.
// Coordinates here are in the receptacle. +z is outward. The rest of
// the simulator applies these contacts to the plug and the fixed socket.
#pragma once
#include "robot.hpp"
#include "geometry_data.hpp"
#include "points.hpp"
namespace bearing {
using namespace research;
enum Source {BAND,BORE,CLIP,SEAL,COUNT};
inline double dot(V3 a,V3 b){return mju_dot3(a.data(),b.data());}
struct Patch {
    V3 p{},n{};
    double depth=0.;
    void plane(V3 point,V3 inward,double compression) {
        if(compression>depth)*this={point,inward,compression};
    }
    // Material of a bore intersected with an entry face and conical lead-in.
    // Penetration of a representative point is the least distance to a
    // bounding half-space. Pressures act only when inside all of them.
    void bore(V3 point,V3 axis,double excess,double start,double funnel,double slope=1.){
        double in=-point[2]-start;
        if(in<=depth||excess<=depth)return;
        double w=1./std::sqrt(1.+slope*slope);
        double ramp=(excess+slope*(in-funnel))*w;
        if(ramp<=depth)return;
        if(excess<=ramp && excess<=in)plane(point,axis,excess);
        else if(ramp<=in)plane(point,{axis[0]*w,axis[1]*w,slope*w},ramp);
        else plane(point,{0.,0.,1.},in);
    }
};
// Aggregate normals per orientation and quadrant. A single contact per bin
// reproduces the resultant elastic normal force and its perpendicular moment.
// The residual couple and tangential velocities inside each bin are approximations.
struct Bin {
    V3 F{},M{},weighted{};
    double pressure=0.,rate=0.,damping=0.;
    std::array<uint64_t,2> positions{};
    int count=0;
    void take(const Patch& p,double k,double b) {
        double f=k*p.depth;
        auto N=scale(f,p.n);
        F=plus(F,N);M=plus(M,cross(p.p,N));
        weighted=plus(weighted,scale(f,p.p));
        pressure+=f;rate+=k;damping+=b;count++;
    }
};
struct UnitStats {
    int active=0,blocks=0;
    double max_mm=0.,pressure=0.,loss=0.,couple=0.;
};
struct Pack {
    UnitStats stats[COUNT];
    int wet=0;
    int slots[128]{};
    std::array<std::array<Bin,48>,COUNT> bins;
    void take(Source s,int j,const Patch& p,double k,double b=0.){
        if(!(p.depth>0.))return;
        bins[s][j].take(p,k,b);
        auto& q=stats[s];q.active++;q.pressure+=p.depth*k*.001;
        q.max_mm=std::max(q.max_mm,p.depth);
    }
    template<class Put> void submit(Put emit){
        for(int s=0;s<COUNT;s++){
          for(auto& q:bins[s])if(q.count){
            double mag=mju_norm3(q.F.data());
            double align=mag/q.pressure;
            if(align<.1)throw std::runtime_error("opposing pressures in one interface group");
            auto n=scale(1./mag,q.F);
            auto p=scale(1./q.pressure,q.weighted);
            auto dif=minus(q.M,cross(p,q.F));
            p=plus(p,scale(1./mag,cross(n,dif)));
            auto& t=stats[s];t.blocks++;
            t.loss+=(q.pressure-mag)*.001;
            t.couple+=std::abs(dot(n,dif))*.001;
            emit(Source(s),p,n,-q.pressure/q.rate,align*q.rate,align*q.damping,q.positions);
          }
        }
    }
};
inline bool channel(V3 p){
    for(const auto& k:geometry::keys){
        if(k.v[0][0]*p[0]+k.v[0][1]*p[1]<0.)continue;
        bool yes=true;
        for(auto& a:k.plane)if(a[0]*p[0]+a[1]*p[1]+a[2]*p[2]<a[3])yes=false;
        if(yes)return true;
    }
    return false;
}
constexpr double pi=3.14159265358979323846;
inline int region(double x,double y,int count=4){
    return std::min(count-1,int((std::atan2(y,x)+pi)*(count/(2.*pi))));
}
struct Axis {double x,y;int side;};
struct Profile {
    std::array<Axis,128> grid;
    V3 spokes[6],spring[36];
    // Material proposals, not certified parameters of the real connector.
    double k_clip=632.8404541,k_bore=98017.32031,k_band=2000.,k_seal=1181.58374;
    Profile(){
        for(int i=0;i<128;i++){
            auto& a=interface_data::axes[i];grid[i]={a[0],a[1],region(a[0],a[1])};
        }
        for(int i=0;i<6;i++)spokes[i]={std::cos(pi*i/3.),std::sin(pi*i/3.),0.};
        for(int i=0;i<36;i++)spring[i]={std::cos(pi*(i+.5)/18.),std::sin(pi*(i+.5)/18.),0.};
    }
    void springs(const Pose& b,Pack& pack) const {
        if(b.p[2]>-7.3)return;
        for(int i=0;i<36;i++){
            auto dir=map3(b.r,spring[i]);
            Patch t;
            for(auto [z,r]:interface_data::band){
                auto p=plus(b.p,plus(scale(z,{b.r[2],b.r[5],b.r[8]}),scale(r,dir)));
                if(p[2]>=0.)break;
                double h=std::sqrt(p[0]*p[0]+p[1]*p[1]);
                if(h<=17.9705+t.depth)continue;
                V3 into{-p[0]/h,-p[1]/h,0.};
                t.bore(p,into,h-17.9705,0.,.381);
            }
            if(t.depth>0.&&!channel(t.p))pack.take(BAND,i,t,k_band,5.);
        }
    }
void contacts(const Pose& b,Pack& w) const {
        springs(b,w);
        if(b.p[2]>-9.4)return;
        const V3 Z{b.r[2],b.r[5],b.r[8]};
        for(int i=0;i<128;i++){
            const auto a=grid[i];
            const V3 root=b.apply({a.x,a.y,0.});
            const double top=-root[2]-Z[2]*9.46150;
            if(top<.73660)continue;
            auto at=[&](double s){return plus(root,scale(s,Z));};
            auto mid=[&](double D){return std::min(15.,(-D-root[2])/Z[2]);};
            Patch hole;
            auto test=[&](V3 v,double radius){
                auto x=v[0]-a.x,y=v[1]-a.y;
                double e=std::sqrt(x*x+y*y);
                if(e+radius<=.46355)return;
                V3 n{-x/e,-y/e,0.};
                hole.bore(minus(v,scale(radius,n)),n,e+radius-.46355,.73660,.4635);
            };
            auto tip=at(9.4615);
            // A circular pin is a conservative radial approximation of the 24-sided shaft.
            if(std::hypot(tip[0]-a.x,tip[1]-a.y)+5.539*std::hypot(Z[0],Z[1])>.46355-.37211){
                for(auto [z,r]:interface_data::tip)test(at(z),r);
                if(mid(1.2001)>9.8287716)test(at(mid(1.2001)),.37211);
                if(hole.depth>0.)w.take(BORE,12*a.side+region(hole.n[0],hole.n[1],12),hole,k_bore);
            }
            if(top<1.598089)continue;
            for(int j=0;j<6;j++){
                auto u=spokes[j];V3 n{-u[0],-u[1],0.};
                Patch leaf;
                auto press=[&](V3 v,double radius){
                    if(-v[2]<1.598089||-v[2]>1.978001)return;
                    double x=v[0]-a.x,y=v[1]-a.y;
                    double lat=x*u[1]-y*u[0];
                    double side=std::max(0.,std::abs(lat)-.090);
                    if(side>=radius)return;
                    double r=std::sqrt(radius*radius-side*side);
                    auto p=plus(v,scale(r,u));
                    if(side>0.){
                        double s=std::copysign(side,lat);
                        p[0]-=s*u[1];p[1]+=s*u[0];
                    }
                    leaf.bore(p,n,x*u[0]+y*u[1]+r-.32211,1.598089,.179911,.12144/.179911);
                };
                if(top<1.978+.368){
                    for(auto [q,r]:interface_data::tip)press(at(q),r);
                }
                // Intersect the axial profile with the two ends of the straight land.
                for(double D:{1.778,1.978}){
                    auto s=mid(D);
                    if(s<9.46150)continue;
                    double r=.372110;
                    if(s<9.8287716){
                       auto& data=interface_data::tip;
                       for(int k=1;k<=7;k++)if(s<=data[k][0]){
                         auto u=data[k-1],v=data[k];
                         r=u[1]+(v[1]-u[1])*(s-u[0])/(v[0]-u[0]);break;
                       }
                    }
                    press(at(s),r);
                }
                if(leaf.depth>0.){
                    w.take(CLIP,j+6*a.side,leaf,k_clip);
                    w.slots[i]++;
                    w.bins[CLIP][j+6*a.side].positions[i/64]|=(uint64_t(1)<<(i%64));
                }
                // Each annular seal boss has its stiffness distributed around
                // six azimuths. The current model has no elastomer hysteresis.
                if(-root[2]>13.96){
                    static constexpr double lip[][2]={{13.2715,.5969},{13.2817,.6350},
                        {13.301,.6560},{13.33,.6711},{13.3477,.6731},{13.7795,.6731}};
                    Patch rubber;
                    for(auto [s,r]:lip){
                       auto p=plus(at(s),scale(r,u));
                       if(p[2]>-.7366)break;
                       double x=p[0]-a.x,y=p[1]-a.y;
                       double R=std::sqrt(x*x+y*y);
                       if(R<=.46355)continue;
                       rubber.bore(p,{-x/R,-y/R,0.},R-.46355,.7366,.4635);
                    }
                    if(rubber.depth>0.)w.take(SEAL,j+6*a.side,rubber,k_seal/6.);
                }
            }
            w.wet+=w.slots[i]>0;
        }
    }
};
} // namespace bearing
