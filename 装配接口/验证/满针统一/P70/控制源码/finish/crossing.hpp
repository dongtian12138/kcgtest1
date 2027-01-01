// Complete overlap monitor for the two original oriented triangle soups.
// This path deliberately does not use the support cones, convex-edge flags or
// signed gap horizon of the original closest-feature accelerator. Any interval
// removed by a separating plane with clearance > travel is safe: each point on
// the moving triangle can move by at most travel. No assumption on manifoldness.
struct Pair { int a,b; };
struct PairSet {
    std::vector<Pair> pairs;
    Xform at;
    bool ready=false;
    void begin(const Xform& f){at=f;ready=true;pairs.clear();}
};
PairSet coarse,band,nearby,quiet;
struct Island {Point q;double lo,hi;int next;};
std::vector<Island> islands;
j35parallel::Query device_check;
std::vector<Pair> retry;std::vector<int> ticket;
struct CrossStats {
    int active=0, filled=0, projected=0, grazing=0, orphan=0, covered=0;
    double depth=0.;
};
CrossStats cross{};
std::vector<V> moving;
std::vector<unsigned long> moved;
unsigned long epoch=0;
long long probes=0,scans=0;
struct Tri {
    V p[3],n;
    V edge(int i)const{return p[i==2?0:i+1]-p[i];}
};
inline V vertex(int k){
    if(moved[k]!=epoch){
      moving[k]=frame.map(A.p[k]);moved[k]=epoch;
    }
    return moving[k];
}
inline Tri worldA(int i) {
    const auto& f=A.f[i];return {{vertex(f.i[0]),vertex(f.i[1]),vertex(f.i[2])},frame.rot(f.n)};
}
inline Tri worldB(int i) const {
    const auto& f=B.f[i];return {{B.p[f.i[0]],B.p[f.i[1]],B.p[f.i[2]]},f.n};
}
static inline bool outside(const Tri& a,const Tri& b,double r){
    double d=a.n.dot(b.p[0]-a.p[0]);
    if(d>r)return a.n.dot(b.p[1]-a.p[0])>r && a.n.dot(b.p[2]-a.p[0])>r;
    if(d< -r)return a.n.dot(b.p[1]-a.p[0])< -r && a.n.dot(b.p[2]-a.p[0])< -r;
    return false;
}
// Edge-plane normals in the local sheet give useful separation when facets
// are nearly parallel. A subset of axes suffices for conservative culling.
static inline bool edge_out(const Tri& a,const Tri& b,double r){
    for(int j=0;j<3;j++){
        const V ax=a.n.cross(a.edge(j));
        const double s=ax.dot(b.p[0]-a.p[j]);
        if(s>=0 || s*s<=r*r*ax.norm2())continue;
        const double t=ax.dot(b.p[1]-a.p[j]),u=ax.dot(b.p[2]-a.p[j]);
        double v=max(t,u);
        if(v<0 && v*v>r*r*ax.norm2())return true;
    }
    return false;
}
static inline bool far_edges(const Tri& a,const Tri& b,double r){
    for(int j=0;j<3;j++){
        const V u=a.edge(j);
        for(int k=0;k<3;k++){
           const V axis=u.cross(b.edge(k));
           double sep=axis.dot(b.p[k]-a.p[j]);
           if(sep*sep<=r*r*axis.norm2())continue;
           double ax=axis.dot(a.p[j?j-1:2]-a.p[j]);
           double bx=axis.dot(b.p[k?k-1:2]-b.p[k])+sep;
           double gap=max(min(0.,ax)-max(sep,bx),min(sep,bx)-max(0.,ax));
           if(gap>0 && gap*gap>r*r*axis.norm2())return true;
        }
    }
    return false;
}
inline bool cull(const Tri&a,const Tri&b,double r)const{
    return outside(a,b,r)||outside(b,a,r)||edge_out(a,b,r)||edge_out(b,a,r)||far_edges(a,b,r);
}
void build_faces(double r){
    coarse.begin(frame);r+=1.e-8;
    const V h{r,r,r};
    for(int i=0;i<int(A.f.size());i++){
        auto a=worldA(i);
        Box q;for(auto p:a.p)q.add(p);
        faces.query({q.lo-h,q.hi+h},0,[&](int j){
           const auto& box=B.f[j].box;
           // Support of the bounding box in the moving normal.
           V d=box.lo-a.p[0],l=box.hi-box.lo;
           const double u=a.n.dot(d);
           const double e=a.n.x*l.x,f=a.n.y*l.y,g=a.n.z*l.z;
           if(u+min(e,0.)+min(f,0.)+min(g,0.)>r || u+max(e,0.)+max(f,0.)+max(g,0.)< -r)return;
           Tri b=worldB(j);
           if(!cull(a,b,r))coarse.pairs.push_back({i,j});
        });
    }
}
void filter_faces(const PairSet& src,PairSet& dst,double r){
    dst.begin(frame);r+=1.e-8;
    int prev=-1;Tri a;
    for(Pair h:src.pairs){
       if(h.a!=prev){prev=h.a;a=worldA(prev);}
       Tri b=worldB(h.b);
       if(!cull(a,b,r))dst.pairs.push_back(h);
    }
}
static inline bool signs(const Tri&a,const Tri&b,double* d){
    for(int k=0;k<3;k++)d[k]=b.n.dot(a.p[k]-b.p[0]);
    return min(min(d[0],d[1]),d[2])<=1.e-10 && max(max(d[0],d[1]),d[2])>=-1.e-10;
}
static inline bool cut_interval(const Tri&a,const double*d,V axis,double& lo,double& hi){
    lo=1.e10;hi=-1.e10;
    for(int j=0;j<3;j++){
        int k=(j+1)%3;
        if(std::abs(d[j])<=1e-10){
            double z=axis.dot(a.p[j]);lo=min(lo,z);hi=max(hi,z);
        }
        if((d[j]<0)!=(d[k]<0)){
            const double t=d[j]/(d[j]-d[k]);
            double z=axis.dot(a.p[j]+a.edge(j)*t);lo=min(lo,z);hi=max(hi,z);
        }
    }
    return lo<=hi;
}
static inline bool intersect(const Tri&a,const Tri&b){
    double x[3],y[3];
    if(!signs(a,b,x)||!signs(b,a,y))return false;
    const auto line=a.n.cross(b.n);
    if(line.norm2()<1.e-20) return !edge_out(a,b,1.e-9)&&!edge_out(b,a,1.e-9)&&!far_edges(a,b,1.e-9);
    V e=line.unit();double al,ah,bl,bh;
    if(!cut_interval(a,x,e,al,ah)||!cut_interval(b,y,e,bl,bh))return false;
    return max(al,bl)<=min(ah,bh)+1.e-9;
}
// Intersecting triangles admit a common plane chart unless both oriented
// normals agree. On the projected polygon the signed height difference is
// affine. Its extreme is at a projected vertex or a projected edge crossing.
// The supplementary normal bisects the local outward and inward face normals.
static Point sheet(const Tri&a,const Tri&b,Pair h) {
    // Both represented flank meshes are radial graphs away from the end
    // faces. Compare heights along their common outward radius, not along
    // individual face bisectors: a bisector can cross a different crest.
    V axis=b.p[0]+b.p[1]+b.p[2];axis.z=0.;
    V dir=axis.unit();
    double ca=dir.dot(a.n),cb=-dir.dot(b.n);
    if(ca<=1.e-6||cb<=1.e-6){
        V turn=a.n-b.n;
        if(turn.norm2()<1.e-16)return {};
        // End faces orthogonal to the local radius need a second chart.
        // Use the smallest positive tilt which reaches both outward sides.
        const double k=1.-a.n.dot(b.n);
        dir=(dir+turn*((1e-5-min(ca,cb))/k)).unit();
        ca=dir.dot(a.n);cb=-dir.dot(b.n);
        if(ca<=1e-10||cb<=1e-10)return {};
    }
    Point best;best.h={h.a,h.b,3};
    auto add=[&](const V& pa,const V& pb){
        // The common radial line segment lies in the projected overlap.
        // Use its shorter normal projection and a contact normal which
        // separates both faces. This is used only for a missing witness.
        V n=(a.n-b.n).unit();
        const double g=dir.dot(pb-pa)*min(ca,cb);
        if(g<best.d){best.d=g;best.n=n;best.p=(pa+pb)*.5;}
    };
    auto in=[](const V& point,const Tri& f){
        for(int i=0;i<3;i++){
            auto u=f.edge(i);
            double side=f.n.cross(u).dot(point-f.p[i]);
            if(side<0 && side*side>1.e-18*u.norm2())return false;
        }
        return true;
    };
    for(int j=0;j<3;j++){
        V va=a.p[j],vb=b.p[j];
        double d1=b.n.dot(va-b.p[0]);
        V q=va+dir*(d1/cb);
        if(in(q,b))add(va,q);
        double d2=a.n.dot(vb-a.p[0]);
        V p=vb-dir*(d2/ca);
        if(in(p,a))add(p,vb);
        V u=a.edge(j);
        for(int k=0;k<3;k++){
            V v=b.edge(k),n=u.cross(v);double det=dir.dot(n);
            if(det*det<1e-24*u.norm2()*v.norm2())continue;
            V z=b.p[k]-va;
            const double s=z.cross(v).dot(dir)/det;
            if(s< -1e-9 || s>1.+1e-9)continue;
            const double t=z.cross(u).dot(dir)/det;
            if(t< -1e-9 || t>1.+1e-9)continue;
            add(va+u*s,b.p[k]+v*t);
        }
    }
    return best;
}
// Failure-path certificate only. A separating direction need not be exact.
// Compare closed intervals enclosing the projections of the represented
// vertices. A zero-width or numerically uncertain gap does not pass.
// Every product and sum is enclosed separately (no fast-math).
static bool certified_disjoint(const Tri& a,const Tri& b) {
    auto side=[](const Tri& t,V dir,bool upper){
        long double result=upper ? -HUGE_VALL : HUGE_VALL;
        const long double toward=upper ? HUGE_VALL : -HUGE_VALL;
        for(const auto& p:t.p){
            long double u=0.;
            for(int i=0;i<3;i++){
                const long double prod=static_cast<long double>(dir[i])*p[i];
                u=std::nextafter(u+std::nextafter(prod,toward),toward);
            }
            if(!std::isfinite(u))return toward;
            result=upper?std::max(result,u):std::min(result,u);
        }
        return result;
    };
    auto separated=[&](V v){
        if(!(v.norm2()>0.))return false;
        return side(a,v,true)<side(b,v,false)||side(b,v,true)<side(a,v,false);
    };
    if(separated(a.n)||separated(b.n))return true;
    for(int j=0;j<3;j++){
        if(separated(a.edge(j).cross(a.n))||separated(b.edge(j).cross(b.n)))return true;
        for(int k=0;k<3;k++)if(separated(a.edge(j).cross(b.edge(k))))return true;
    }
    return false;
}

void monitor(double motion){
    if(moved.empty()){moving.resize(A.p.size());moved.resize(A.p.size());}
    ++epoch; ++scans;
    constexpr double large=.18,medium=.032,fine=.004,tiny=.00035;
    bool refresh=!coarse.ready||frame.bound(coarse.at,A.radius)>large;
    if(refresh)build_faces(large);
    if(refresh||frame.bound(band.at,A.radius)>medium){filter_faces(coarse,band,medium);refresh=true;}
    if(refresh||frame.bound(nearby.at,A.radius)>fine){
        filter_faces(band,nearby,fine);quiet.ready=false;
    }
    const bool idle=motion<.00005;
    if(idle && (!quiet.ready||frame.bound(quiet.at,A.radius)>tiny))filter_faces(nearby,quiet,tiny);
    const auto& pairs=(idle?quiet:nearby).pairs;
    probes+=pairs.size();
    int prev=-1;Tri a;
    // Existing closest-point witnesses already include the angular
    // discretization of three different surface families. Intersecting
    // tessellation triangles must not add opposing constraints in the
    // very same area where a supporting primitive already exists.
    // Separate turns on the same azimuth. A sector spans 1/nqring of a
    // turn (7.62/nqring mm of helical advance); distinct starts are separated
    // by 2.54 mm. Only merge if the entire group fits in half a pitch.
    constexpr double halfPitch=(7.62/3.)*.5;
    islands.clear();
    std::array<int,nqring> head{};head.fill(-1);
    const bool many=pairs.size()>=512;
    if(many){
       double z[3*nqring];for(int j=0;j<3*nqring;j++)z[j]=contacts[j].d<=0.?contacts[j].p.z:1.e30;
       device_check.scan(0,A,B,frame,pairs,z);
       retry.clear();ticket.clear();
       int first=0;
       for(const auto& b:device_check.blocks){
           cross.active+=b.count;cross.covered+=b.count;cross.projected+=b.count;
           cross.grazing+=b.extra;cross.depth=max(cross.depth,b.value);
           for(auto mask:b.mask){
               while(mask){int j=first+__builtin_ctz(mask);retry.push_back(pairs[j]);ticket.push_back(j);mask&=mask-1;}
               first+=32;
           }
       }
    }
    int sequence=0;
    for(Pair h:(many?retry:pairs)){
       const auto* z0=many?&device_check.candidates[ticket[sequence++]]:nullptr;
       Point q{};int direction=-1;Tri b{};
       if(z0&&z0->usable){
           q=Point{z0->d,{z0->x,z0->y,z0->z},{z0->nx,z0->ny,z0->nz},{h.a,h.b,3}};
           direction=z0->bin;
       }else{
           if(h.a!=prev){prev=h.a;a=worldA(prev);}
           b=worldB(h.b);
           if(!intersect(a,b))continue;
           q=sheet(a,b,h);
       }
       cross.active++;
       if(q.d>1e-8||!std::isfinite(q.d)||q.n.norm2()<.999999){
           if(certified_disjoint(a,b)){--cross.active;continue;}
           cross.orphan++;continue;
       }
       cross.projected++;
       if(q.d>=0){q.d=0.;cross.grazing++;}
       cross.depth=max(cross.depth,-q.d);
       const int k=direction<0?slot(q)%nqring:direction;
       bool covered=false;
       for(int j=k;j<3*nqring;j+=nqring) {
           const auto& c=contacts[j];
           if(c.d<=0 && std::abs(c.p.z-q.p.z)<=halfPitch) {covered=true;break;}
       }
       if(covered){++cross.covered;continue;}
       int z=head[k];
       for(;z>=0;z=islands[z].next){
           auto& u=islands[z];
           double lo=min(q.p.z,u.lo),hi=max(q.p.z,u.hi);
           if(hi-lo>halfPitch)continue;
           if(q.d<u.q.d || (q.d==u.q.d && q.h<u.q.h))u.q=q;
           u.lo=lo;u.hi=hi;
           break;
       }
       if(z<0){int prior=head[k];head[k]=int(islands.size());islands.push_back({q,q.p.z,q.p.z,prior});}
       ++cross.covered;
    }
    // Depth remains conservative even for sheets already represented by a
    // supporting primitive. Every unresolved island enters the physical solve.
    if(cross.active)min_d=min(min_d,-cross.depth);
    for(const auto& u:islands){
       const Point*chosen=nullptr;
       const int sector=slot(u.q)%nqring;
       for(const Point& p:local_support[sector]){
           // Require coverage of the ENTIRE cluster in the original half
           // pitch. Never select a feature whose normal points the other way.
           if(u.hi-p.p.z>halfPitch||p.p.z-u.lo>halfPitch||p.n.dot(u.q.n)<=0.)continue;
           if(chosen&&(p.d>chosen->d||(p.d==chosen->d&&!(p.h<chosen->h))))continue;
           bool used=false;
           for(const Point& c:contacts){
               if(c.d<=0.&&c.h.kind==p.h.kind&&c.h.a==p.h.a&&c.h.b==p.h.b){used=true;break;}
           }
           if(!used)chosen=&p;
       }
       // An angular bin boundary is not a material edge. When a bin has no
       // local extremum, an incident feature can be on the other side. Each
       // primitive has to share a vertex with the corresponding triangle.
       if(!chosen){
           auto incident=[](const Mesh& m,int face,int kind,int id){
               const auto& f=m.f[face];
               auto has=[&](int v){return f.i[0]==v||f.i[1]==v||f.i[2]==v;};
               if(kind==0)return has(id);
               if(kind==2)return has(m.e[id].a)||has(m.e[id].b);
               const auto& other=m.f[id];
               return has(other.i[0])||has(other.i[1])||has(other.i[2]);
           };
           double distance=1.e9;
           for(int k:{(sector+nqring-1)%nqring,(sector+1)%nqring})for(const Point& p:local_support[k]){
               if(u.hi-p.p.z>halfPitch||p.p.z-u.lo>halfPitch||p.n.dot(u.q.n)<=0.)continue;
               const double d=(p.p-u.q.p).norm2();
               if(d>=distance)continue;
               if(!incident(A,u.q.h.a,p.h.kind,p.h.a))continue;
               if(!incident(B,u.q.h.b,p.h.kind==2?2:1-p.h.kind,p.h.b))continue;
               bool used=false;
               for(const Point& c:contacts){
                   if(c.d<=0.&&c.h.kind==p.h.kind&&c.h.a==p.h.a&&c.h.b==p.h.b){used=true;break;}
               }
               if(!used){chosen=&p;distance=d;}
           }
       }
       contacts.push_back(chosen?*chosen:u.q); ++cross.filled;
    }
}
