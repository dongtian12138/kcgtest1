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
// Quadrature in the socket frame. A group has a common contact family,
// and all seal normals have identical axial components. The positions
// below are equivalent application points, not additional physical pins.
struct Bin {
    V3 F{},M{},weighted{};
    double pressure=0.,rate=0.,damping=0.;
    std::array<uint64_t,2> positions{};
    int count=0;
    void take(const Patch& p,double k,double b) {
        const double f=k*p.depth;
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
    static constexpr int stride=48;
    std::array<std::array<Bin,3*stride>,COUNT> bins;
    static int group(int sector,const Patch& p) {
        return sector+stride*(p.n[2]==0. ? 0 : (p.n[2]==1. ? 2 : 1));
    }
    // The stiff pin-to-bore contacts are few and can be kept individually.
    struct Site { V3 p,n; double depth,k,b; int next; };
    struct List {
        int first=-1;
        V3 origin{},s1{};
        double s2=0.,r2=0.;
        V3 low{},hi{};
        void extend(const V3& p,bool init){
            for(int i=0;i<3;i++){
                low[i]=init?p[i]:std::min(p[i],low[i]);
                hi [i]=init?p[i]:std::max(p[i],hi[i]);
            }
            r2=std::max(r2,p[0]*p[0]+p[1]*p[1]);
        }
        bool inside(const V3& p)const{
            for(int i=0;i<3;i++) if(!(p[i]>=low[i]-1e-10 && p[i]<=hi[i]+1e-10))return false;
            return p[0]*p[0]+p[1]*p[1]<=r2+1.e-9;
        }
    };
    std::array<Site,128+6*128> sites;
    std::array<List,3*stride> seals;
    int used=0,bores=-1;
    // Sparse clearing never changes accumulation or solver order.
    std::array<std::array<uint64_t,3>,COUNT> occupied{};
    template<class Action>void for_active(int s, Action act){
        for(int k=0;k<3;k++){
            uint64_t v=occupied[s][k];
            while(v){
                int j=64*k+__builtin_ctzll(v);
                act(j);
                v&=v-1;
            }
        }
    }
    void reset(){
        for(int t=0;t<COUNT;t++){
            for_active(t,[&](int i){
                bins[t][i]=Bin{};
                if(t==SEAL)seals[i]=List{};
            });
            occupied[t].fill(0);
            stats[t]=UnitStats{};
        }
        wet=used=0;bores=-1;
        std::fill_n(slots,128,0);
    }
    void take(Source s,int j,const Patch& p,double k,double b=0.){
        if(!(p.depth>0.))return;
        const int idx=group(j,p);
        if(idx<0||idx>=3*stride||!std::isfinite(p.depth))throw std::runtime_error("invalid point");
        auto& bin=bins[s][idx];
        occupied[s][idx>>6]|=uint64_t(1)<<(idx&63);
        if(s==BORE||s==SEAL){
            if(used>=int(sites.size()))throw std::runtime_error("contact samples overflow");
            int& head=s==BORE?bores:seals[idx].first;
            sites[used]={p.p,p.n,p.depth,k,b,head};head=used++;
            if(s==SEAL){
                auto& u=seals[idx];
                u.extend(p.p,!bin.count);
                if(!bin.count)u.origin=p.n;
                auto delta=minus(p.n,u.origin);
                double w=k*p.depth;
                u.s1=plus(u.s1,scale(w,delta));
                u.s2+=w*dot(delta,delta);
            }
        }
        bin.take(p,k,b);
        auto& q=stats[s];q.active++;q.pressure+=p.depth*k*.001;
        q.max_mm=std::max(q.max_mm,p.depth);
    }
    template<class Put> void submit(Put emit){
        for(int s=0;s<COUNT;s++){
            auto& stat=stats[s];
            auto individual=[&](int head){
                for(int j=head;j>=0;j=sites[j].next){
                    auto& v=sites[j];
                    emit(Source(s),v.p,v.n,-v.depth,v.k,v.b,std::array<uint64_t,2>{});
                    stat.blocks++;
                }
            };
            if(s==BORE){ individual(bores); continue; }
            for_active(s,[&](int j){
                auto& q=bins[s][j];
                if(q.count==0)return;
                double mag=mju_norm3(q.F.data());
                double align=mag/q.pressure;
                const auto n=scale(1./q.pressure,q.F);
                const auto center=scale(1./q.pressure,q.weighted);
                const auto D=minus(scale(1./q.pressure,q.M),cross(center,n));
                if(s==SEAL&&q.count>1){
                    auto& h=seals[j];
                    const auto d0=scale(1./q.pressure,h.s1);
                    const double variance=std::max(0.,h.s2/q.pressure-dot(d0,d0));
                    const double beta=std::sqrt(variance);
                    const double radial=std::hypot(n[0],n[1]);
                    if(q.count==2||align<.75||(beta>1.e-10&&radial<1.e-5)){
                        individual(h.first);return;
                    }
                    if(beta>1.e-10){
                        // The two unit normals lie on the original cone.
                        // u x n + beta v x tangent must reproduce D.
                        const V3 tangent={-n[1]/radial,n[0]/radial,0.};
                        V3 u{},v{};
                        if(n[2]>.25){
                            // Keep both points at the mean axial depth.
                            u={-D[1]/n[2],D[0]/n[2],0.};
                            const double r=(D[2]-cross(u,n)[2])/beta;
                            v={r*tangent[1],-r*tangent[0],0.};
                        }else{
                            const double nn=dot(n,n);
                            u=scale(1./nn,cross(n,D));
                            v=scale(dot(n,D)/(nn*beta),cross(tangent,n));
                        }
                        const V3 midpoint=plus(center,u),p0=plus(midpoint,v),p1=minus(midpoint,v);
                        const V3 offset=scale(beta,tangent),n0=plus(n,offset),n1=minus(n,offset);
                        // Use the actual patch bounds. Revert to its individual elements
                        // when either equivalent arm leaves the sampled box or radial range.
                        if(!h.inside(p0)||!h.inside(p1)){
                            individual(h.first);return;
                        }
                        const double h0=-q.pressure/q.rate;
                        emit(Source(s),p0,n0,h0,.5*q.rate,.5*q.damping,q.positions);
                        emit(Source(s),p1,n1,h0,.5*q.rate,.5*q.damping,q.positions);
                        stat.blocks+=2;
                        auto restored=scale(.5*q.pressure,plus(cross(p0,n0),cross(p1,n1)));
                        stat.loss+=.001*std::abs(q.pressure*(1.-.5*(mju_norm3(n0.data())+mju_norm3(n1.data()))));
                        stat.couple+=.001*mju_norm3(minus(restored,q.M).data());
                        return;
                    }
                }
                if(align<.1)throw std::runtime_error("opposing pressures in one interface group");
                const auto normal=scale(1./mag,q.F);
                auto p=center;
                auto dif=minus(q.M,cross(p,q.F));
                p=plus(p,scale(1./mag,cross(normal,dif)));
                stat.blocks++;
                stat.loss+=std::abs(q.pressure-mag)*.001;
                stat.couple+=.001*mju_norm3(minus(cross(p,q.F),q.M).data());
                emit(Source(s),p,normal,-q.pressure/q.rate,align*q.rate,align*q.damping,q.positions);
            });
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
                    // On a straight leaf, the signed tangential velocity from
                    // unit spin changes sign at x*nx + y*ny = 0. Keep both sides separate.
                    const bool back = leaf.n[2]==0. && leaf.p[0]*leaf.n[0]+leaf.p[1]*leaf.n[1]<0.;
                    const int cell=j+6*a.side+(back ? 24 : 0);
                    w.take(CLIP,cell,leaf,k_clip);
                    w.slots[i]++;
                    w.bins[CLIP][Pack::group(cell,leaf)].positions[i/64]|=(uint64_t(1)<<(i%64));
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
