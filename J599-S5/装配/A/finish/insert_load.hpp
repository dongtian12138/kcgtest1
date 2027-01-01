// Compliant interface profiles derived in mm from the assembly asset.
// Coordinates here are in the receptacle. +z is outward. The rest of
// the simulator applies these contacts to the plug and the fixed socket.
#pragma once
#include "robot.hpp"
#include "geometry_data.hpp"
#include "points.hpp"
#include "mate_tables.hpp"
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
    // Sliding memory stays attached to an individual strip or jaw.
    // A change in quadrant, slope or bin must not transfer shear to a neighbour.
    static constexpr int strips=36, jaws=256, count_shear=strips+jaws;
    struct PointSpring {int slot,pin; Patch p; double kn;};
    std::array<PointSpring,count_shear> patches;
    int np=0, emitting=-1;
    void take_shear(Source kind,int index,int pin,const Patch& p,double k){
        if(index<0||index>=count_shear||np>=count_shear||!(p.depth>0.))
            throw std::runtime_error("invalid sliding patch");
        patches[np++]={index,pin,p,k};
        auto& q=stats[kind];q.active++;q.pressure+=k*p.depth*.001;
        q.max_mm=std::max(q.max_mm,p.depth);
    }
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
        wet=used=np=0;bores=emitting=-1;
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
            if(s==BAND||s==CLIP){
                for(int j=0;j<np;++j){
                    const auto& point=patches[j];
                    if((s==BAND)!=(point.slot<strips))continue;
                    emitting=point.slot;
                    std::array<uint64_t,2> mask{};
                    if(point.pin>=0)mask[point.pin/64]|=std::uint64_t(1)<<(point.pin%64);
                    emit(Source(s),point.p.p,point.p.n,-point.p.depth,point.kn,0.,mask);
                    ++stat.blocks;
                }
                emitting=-1;continue;
            }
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
// The active set is evaluated in the physical socket frame (+z out).
// N, mm in the unit-cell laws. B4 passes mm, kg, s into the constraint solver.
struct Profile {
    bool reversed[128]{};
    unsigned long long outside_leaf=0, outside_shield=0, wrong_hole=0;
    static double root_compliance(double s){
        using namespace article;
        return at(bend,std::max(0.,(s-bend0)*bendi));
    }
    struct Axis {
        int i;double a;
        template<int N> Axis(const double (&x)[N],double v){
            i=std::clamp(int(std::upper_bound(x,x+N,v)-x)-1,0,N-2);
            a=std::clamp((v-x[i])/(x[i+1]-x[i]),0.,1.);
        }
    };
    // The three force groups result from one solve: both bent blades, the
    // pin bending in X and Y, and unilateral contacts in the bore and tube.
    static void read_port(double (&value)[12],double d,double r,double a){
        using namespace article;
        Axis z(depths,d),x(radial_grid,r),y(article::angles,a);
        constexpr int ne=sizeof(radial_grid)/sizeof(double),na=sizeof(article::angles)/sizeof(double);
        constexpr int stride=12*sizeof(float);
        // At the radial origin the bore is clear and the two curved
        // jaws are mirror images. Use the exact common-tangent curve on that
        // boundary, with the same linear radial interpolation as elsewhere.
        if(x.i==0){
            double q=(d-central_min)*central_inv;
            const double f=(1.-x.a)*at(central_port,q,0);
            value[4]=f;value[8]=-f;
            value[6]=value[10]=(1.-x.a)*at(central_port,q,1);
            value[7]=value[11]=(1.-x.a)*at(central_port,q,2);
            if(x.a==0.)return;
        }
        for(int i=0;i<2;i++)for(int j=(x.i==0?1:0);j<2;j++){
            float row[24];
            const double w=(i?z.a:1.-z.a)*(j?x.a:1.-x.a);
            const size_t offset=(((z.i+i)*ne+x.i+j)*na+y.i)*stride;
            std::memcpy(row,forces+offset,sizeof(row));
            for(int k=0;k<12;k++)value[k]+=w*(double(row[k])+y.a*(double(row[k+12])-row[k]));
        }
    }
    void paired(Pack&w,int i,V3 root,const V3& Z,double D,double dx,double dy,int quadrant){
        using namespace article;
        const double r=std::hypot(dx,dy),d=D+(1.-Z[2])*tip;
        const double angle=r>1.e-13?std::atan2(std::abs(dy),std::abs(dx)):0.;
        const double sx=dx>=0.?1.:-1.,sy=dy>=0.?1.:-1.;
        double a[12]{};
        read_port(a,d,r,angle);
        for(int j=0;j<3;j++){
            const double *v=a+4*j;
            const double lateral=std::hypot(v[0],v[1]),force=std::hypot(lateral,v[2]);
            if(force<1.e-9)continue;
            const bool wall=j==0;
            const double station=lateral>1.e-10?std::clamp(v[3]/lateral,wall?socket_face:1.87,wall?6.50:post_start):2.24;
            const double s=std::clamp((D-station)/Z[2],tip,pin_support);
            V3 p=plus(root,scale(s,Z));
            if(lateral>1.e-10){
                const double q=std::max(0.,tip_land-s);
                const double radius=shaft-arc+std::sqrt(std::max(0.,arc*arc-q*q));
                p[0]+=sx*v[0]*radius/lateral;p[1]+=sy*v[1]*radius/lateral;
            }
            V3 N{-sx*v[0]/force,-sy*v[1]/force,v[2]/force};
            if(wall){
                const double K=station<cup_entry?1800.:4800.;
                const double elastic=1./(root_compliance(s)+1./K);
                w.take(BORE,quadrant,Patch{p,N,force/elastic},1000.*elastic);
            }else{
                // v[4..7] is the +local x leaf before mirroring.
                // Mirroring across x swaps the two physical leaves.
                const int side=(j-1)^(sx<0.);
                w.take_shear(CLIP,Pack::strips+2*i+side,i,Patch{p,N,force/jaw_k},1000.*jaw_k);
                w.slots[i]++;
            }
        }
        w.wet+=w.slots[i]>0;
    }
    // Signed forces on flat rubber patches. Negative values can occur when a
    // lip snaps beyond a restriction and actively draws the plug inward.
    static void rubber(Pack&w,V3 r,double val,int sector){
        if(std::abs(val)<1e-10)return;
        const double sign=std::copysign(1.,val);
        w.take(SEAL,sector,Patch{r,{0.,0.,sign},std::abs(val)/10.},10000.);
    }
    // Empirical geometry, reduced by a coupled axial/radial spring calculation.
    // Each finger uses its own instantaneous point on the loaded strip.
    struct EMIData { double radial,axial,station; bool valid; };
    static EMIData read_strip(double depth,double offset){
        using namespace article;
        double x=std::clamp((depth-strip_d0)*strip_di,0.,double(strip_nd-1));
        double y=std::clamp((offset-strip_y0)*strip_yi,0.,double(strip_ny-1));
        int a=std::min(strip_nd-2,int(x)),b=std::min(strip_ny-2,int(y));
        x-=a;y-=b;
        double F=0.,A=0.,arm=0.;bool valid=true;
        for(int i=0;i<2;i++)for(int j=0;j<2;j++){
            const double w=(i?x:1.-x)*(j?y:1.-y);
            if(w<=0.)continue;
            const int k=(b+j)*strip_nd+(a+i);
            float data[3];std::memcpy(data,strip_values+k*sizeof(data),sizeof(data));
            F+=w*data[0];A+=w*data[1];arm+=w*data[0]*data[2];
            if(w>1.e-9 && !strip_valid[k]) valid=false;
        }
        return {F,A,(F>1e-9?arm/F:article::band_crest),valid && offset<=-strip_y0+1e-9};
    }
    double band_radial=0.,band_elastic=0.,band_offset=0.,band_station=0.;
    int band_count=0;
    void band(const Pose& b,Pack&w){
        using namespace article;
        band_count=0;band_radial=band_elastic=band_offset=band_station=0.;
        if(b.p[2]>-6.)return;
        const V3 z{b.r[2],b.r[5],b.r[8]};
        if(z[2]<.90)throw std::runtime_error("strip outside guided pose");
        const double width=7.45*(pi/180.);
        for(int i=0;i<36;i++){
            const double angle=(i+.5)*pi/18.;
            const V3 u=map3(b.r,{std::cos(angle),std::sin(angle),0.});
            double D=(-b.p[2]-guide_r*u[2])/z[2];
            if(D<strip_d0)continue;
            double station=band_crest,offset=0.,R=0.;
            EMIData v{};V3 Q{};
            for(int it=0;it<4;it++){
                Q=plus(b.p,plus(scale(station,z),scale(guide_r,u)));
                R=std::hypot(Q[0],Q[1]);offset=R-guide_r;
                if(offset<strip_y0){v.radial=0.;break;}
                v=read_strip(D,offset);
                if(v.radial<=1.e-9 || std::abs(station-v.station)<1.e-7)break;
                station=v.station;
            }
            if(v.radial<=1.e-9)continue;
            const double nx=Q[0]/R,ny=Q[1]/R;
            double fraction=1.;
            for(const auto& slot:keyway){
                double c=nx*slot[0]+ny*slot[1];
                if(c<.975)continue;
                const double d0=std::acos(std::clamp(c,-1.,1.)),a=slot[2];
                fraction-=std::max(0.,std::min(a,d0+.5*width)-std::max(-a,d0-.5*width))/width;
            }
            if(fraction<1.e-8)continue;
            if(!v.valid)outside_shield++;
            const double gradient=v.axial/v.radial;
            if(!std::isfinite(gradient) || std::abs(gradient*band_mu)>=1.)
                throw std::runtime_error("unresolved strip tangent");
            // Use a single work-equivalent contact per strip. The normal
            // pressure is rebalanced with the radial component of friction.
            const double c=1./std::hypot(1.,gradient);
            const double radius=guide_r+std::clamp(Q[2]+chamfer,0.,chamfer);
            const V3 N{-c*nx,-c*ny,c*gradient};
            Q[0]=nx*radius;Q[1]=ny*radius;
            const double target=fraction*v.radial/c;
            w.take_shear(BAND,i,-1,Patch{Q,N,target/10.},10000.);
            band_count++;band_station+=fraction*v.radial*v.station;
            band_radial+=fraction*v.radial;band_elastic+=fraction*v.axial;
            band_offset=std::max(band_offset,offset);
        }
        if(band_radial>0.)band_station/=band_radial;
    }
    struct Wall {
        double excess=0.,radius=0.,s=0.,slope=0.,K=0.;V3 rad{},point{};
    };
    // Find the deepest incompatible radial section at tips, chamfer tangencies,
    // guide breakpoints and hood mouth. Evaluate the radial compliance where loaded.
    void pin(Pack&w,int i,V3 root,const V3& Z,double D,double tx,double ty){
        using namespace article;
        const double pitchX=axes[i][0],pitchY=axes[i][1];
        auto position=[&](double s){return plus(root,scale(s,Z));};
        const double top=D-tip*Z[2];
        if(top<socket_face)return;
        int quadrant=region(pitchX,pitchY);
        double e0=std::hypot(tx,ty);
        if(e0+flat>=.5*entry_d){
            // The tip meets the face. It must not silently select a new socket.
            if(e0>1.)wrong_hole++;
            w.take(BORE,quadrant,Patch{position(tip),{0.,0.,1.},top-socket_face},1000000.);
            return;
        }
        // Horizontal offset at the contact section. Tilt changes the depth
        // of every pin independently. Fall back to geometric wall contact
        // outside the table. Do not extrapolate a successful electrical mate.
        const double refD=D+(1.-Z[2])*tip;
        if(refD>=depths[0]){
            constexpr int ne=sizeof(radial_grid)/sizeof(double);
            const auto center=position(std::clamp((D-2.24)/Z[2],tip,pin_support));
            const double dx=center[0]-pitchX,dy=center[1]-pitchY;
            if(std::hypot(dx,dy)<=radial_grid[ne-1]){
                paired(w,i,root,Z,D,dx,dy,quadrant);return;
            }
            if(top>1.87)outside_leaf++;
        }
        const double rb=.5*bore_d,ra=.5*entry_d,rc=.5*cup_throat_d,rm=.5*cup_opening_d;
        const double depthA=socket_face+land,depthB=depthA+ra-rb;
        const double depthC=cup_entry+rm-rc;
        Wall wall{};
        if(e0+5.56*std::hypot(Z[0],Z[1])>rc-shaft){
            auto test=[&](double dep,double s,double R,bool metal){
                if(dep>top||s<tip-1.e-9||s>pin_support+1.e-9)return;
                V3 p=position(s);
                const double x=p[0]-pitchX,y=p[1]-pitchY;
                const double t=std::max(0.,tip_land-s);
                const double q=std::sqrt(std::max(1.e-12,arc*arc-t*t));
                const double r=shaft-arc+q;
                const double e=std::hypot(x,y);
                const double excess=e+r-R;
                if(excess<=wall.excess)return;
                wall={excess,r,s,t/q,metal?4800.:1800.,{x/e,y/e,0.},p};
            };
            auto at_depth=[&](double dep,double R,bool metal){test(dep,(D-dep)/Z[2],R,metal);};
            at_depth(socket_face,ra,false);at_depth(depthA,ra,false);at_depth(depthB,rb,false);
            at_depth(cup_entry,rb,false);at_depth(depthC,rc,true);at_depth(depthC+.09,rc,true);
            const double sc=tip_land-arc*std::sqrt(.5),zs=D-Z[2]*sc;
            if(zs>depthA&&zs<depthB)test(zs,sc,ra+depthA-zs,false);
            if(zs>cup_entry&&zs<depthC)test(zs,sc,rm+cup_entry-zs,true);
            if(top>=depthB && top<cup_entry)test(top,tip,rb,false);
            if(top>=depthC && top<depthC+.09)test(top,tip,rc,true);
            // Include the shaft tangent in long constant-radius sections.
            double end=D-Z[2]*tip_land;
            if(end>depthB&&end<cup_entry)test(end,tip_land,rb,false);
            if(end>depthC&&end<depthC+.09)test(end,tip_land,rc,true);
        }
        if(wall.excess>0.){
            const double C=root_compliance(wall.s);
            const double k=1./(C+1./wall.K),u=1./std::hypot(1.,wall.slope);
            V3 N=plus(scale(-u,wall.rad),V3{0.,0.,wall.slope*u});
            auto pos=plus(wall.point,scale(wall.radius,wall.rad));
            w.take(BORE,quadrant,Patch{pos,N,wall.excess*u},1000.*k/(u*u));
        }
    }
    void contacts(const Pose&b,Pack&w){
        using namespace article;
        band(b,w);if(b.p[2]>-9.)return;
        const V3 Z{b.r[2],b.r[5],b.r[8]};
        if(Z[2]<.90)throw std::runtime_error("insert model outside registered keyway pose");
        const double D=-b.p[2];
        for(int i=0;i<128;i++){
            const auto& a=article::axes[i];
            const V3 r=b.apply({a[0],a[1],0.});
            if constexpr(pairs){
                pin(w,i,r,Z,-r[2],r[0]+Z[0]*tip-a[0],r[1]+Z[1]*tip-a[1]);
            }
            if(D>13.4){
                V3 p=plus(r,scale(lip_a,Z));
                const double s=lip_a-p[2];
                if(s>=shoulder)reversed[i]=true;
                if(s<lip0)reversed[i]=false;
                p[2]=-socket_face;
                rubber(w,p,g_lip*at(lip,(s-lip0)*lipi,reversed[i]?1:0),region(a[0],a[1],24));
            }else reversed[i]=false;
        }
        if(D>13.8){
            for(int i=0;i<48;i++){
                const double q=2.*pi*(i+.5)/48;
                auto p=b.apply({seal_radius*std::cos(q),seal_radius*std::sin(q),0.});
                double depth=-p[2];p[2]=-touch;
                rubber(w,p,g_ring*at(annulus,(depth-annulus0)*annulusi)/48.,24+region(p[0],p[1],24));
            }
        }
    }
};
} // namespace bearing
