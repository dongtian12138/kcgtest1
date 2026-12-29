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
                // Keep opposed leaves in separate cones. The pressure
                // condenser only combines contacts with compatible normals.
                int bin=2*quadrant+(N[0]<0.?1:0)+(N[1]<0.?8:0)+
                    ((N[0]*p[0]+N[1]*p[1]<0.)?16:0);
                Patch pressure{p,N,force/jaw_k};
                w.take(CLIP,bin,pressure,1000.*jaw_k);
                w.bins[CLIP][Pack::group(bin,pressure)].positions[i/64]|=(std::uint64_t(1)<<(i%64));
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
    void band(const Pose&b,Pack&w){
        using namespace article;
        if(b.p[2]>-6.)return;
        const V3 z{b.r[2],b.r[5],b.r[8]};
        const double width=7.45*(pi/180.);
        for(int i=0;i<36;i++){
            const double theta=(i+.5)*pi/18.;
            const V3 dir=map3(b.r,{std::cos(theta),std::sin(theta),0.});
            double best=0,gradient=0.;V3 Q{};
            V3 last{};double e0=0.;
            for(unsigned j=0;j<sizeof(emi)/sizeof(emi[0]);j++){
                V3 p=plus(b.p,plus(scale(emi[j][0],z),scale(emi[j][1],dir)));
                const double e=std::hypot(p[0],p[1])-guide_r;
                if(j&&last[2]<=-chamfer&&p[2]>-chamfer){
                    const double t=(-chamfer-last[2])/(p[2]-last[2]);
                    const double h=e0+t*(e-e0);
                    if(h>best){best=h;gradient=(e-e0)/(p[2]-last[2]);Q=plus(last,scale(t,minus(p,last)));}
                }
                if(p[2]>0.)break;
                double k=std::max(0.,p[2]+chamfer);
                if(e-k>best){Q=p;best=e-k;gradient=k>0?1.:0.;}
                last=p;e0=e;
            }
            if(best<=0.)continue;
            const double R=std::hypot(Q[0],Q[1]);
            double fraction=1.;
            for(const auto& slot : keyway){
                double v=(Q[0]*slot[0]+Q[1]*slot[1])/R;
                if(v<.975)continue;
                double d=std::acos(std::clamp(v,-1.,1.)),a=slot[2];
                const double hole=std::min(a,d+.5*width)-std::max(-a,d-.5*width);
                fraction-=std::max(0.,hole)/width;
            }
            if(fraction<1e-8)continue;
            double force=at(shield,(best-shield0)*shieldi);
            const double entryD=-b.p[2]-dir[2]*guide_r+(1.-z[2])*(-b.p[2]-chamfer);
            if(entryD>ramp_slope0)gradient=at(ramp_slope,(entryD-ramp_slope0)*ramp_slopei);
            fraction*=coverage_scale;
            if(best>.36){
                outside_shield++;
                force+=(best-.36)*shieldi*(shield[360][0]-shield[359][0]);
            }
            const double t=1./std::hypot(1.,gradient);
            V3 N{-t*Q[0]/R,-t*Q[1]/R,t*gradient};
            double gap=best*t;
            w.take(BAND,i,Patch{Q,N,gap},1000.*force*fraction/(t*gap));
        }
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
