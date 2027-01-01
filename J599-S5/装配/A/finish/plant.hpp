#include <sstream>
#include "digit_meter.hpp"
// One state, one arm, three articulated fingers, body, captive ring and socket.
// Contacts here join the same implicit constrained step as jaws and guide keys.
#pragma once
// Compute the least translation that removes overlap for one pair of finite
// starts. This supplements the original bounded lookup only where it fails.
// For a triangle pair, the forbidden translations form one convex polytope
// (their Minkowski difference). Its supporting planes are obtained by SAT.
// For several triangle pairs the forbidden region is their union.
//
// Branch on the faces of a polytope containing the current trial translation.
// Each child requires one external half-space. The closest point in the
// accumulated half-spaces is a lower bound on the norm of any descendant.
// Projecting a violated half-space reduces the dimension by one. Refuse
// uncertified answers on budget exhaustion. Lengths are in millimetres.
#include "surface.hpp"
#include <array>
#include <vector>
#include <cmath>
#include <stdexcept>
namespace envelope {
using namespace threaded;
struct Axis {V n;double h;int id;int ia,ib;};
struct Cell {
    int a,b,m=0;
    std::array<Axis,34> plane;
};
struct Search {
    std::vector<Cell> zones;
    std::vector<const Axis*> stack,solution;
    long count=0;
    double best2=0.,radius=.080,extra=0.;
    V best{};
    int deepest=0;
    double max_radius=0.,zspan=0.,width=0.,minz=0.,maxz=0.,p_error=0.,twist_residual=0.;
    int intersecting=0,used=0;
    V axis0{};
    double signed_arm=0.;

    bool add(Scene::Tri x,Scene::Tri y,int a,int b){
        Cell t{};t.a=a;t.b=b;
        auto split=[&](V axis,int id){
            double l=axis.norm2();
            if(l<1.e-25)return true;
            V n=axis*(1./std::sqrt(l));
            double u=n.dot(x.p[0]-y.p[0]);
            double f=n.dot(x.p[1]-x.p[0]),g=n.dot(x.p[2]-x.p[0]);
            double h=n.dot(y.p[1]-y.p[0]),j=n.dot(y.p[2]-y.p[0]);
            double d0=u+max(0.,max(f,g))-min(0.,min(h,j))+extra;
            double d1=-u-min(0.,min(f,g))+max(0.,max(h,j))+extra;
            if(d0< -radius||d1< -radius)return false;
            if(d0<=radius)t.plane[t.m++]={n,d0,id,a,b};
            if(d1<=radius)t.plane[t.m++]={-n,d1,id,a,b};
            return true;
        };
        if(!split(x.n,0)||!split(y.n,1))return false;
        for(int i=0;i<3;i++)for(int j=0;j<3;j++){
            V u=x.edge(i),v=y.edge(j);
            if(!split(u.cross(v),2+i*3+j))return false;
        }
        if(x.n.cross(y.n).norm2()<=1.e-20)for(int i=0;i<3;i++){
            if(!split(x.n.cross(x.edge(i)),11+i)||!split(y.n.cross(y.edge(i)),14+i))return false;
        }
        bool active=true;
        for(int j=0;j<t.m;j++)if(t.plane[j].h < -2.e-10)active=false;
        if(active){
            if(!intersecting){
                axis0=y.p[0];axis0.z=0.;axis0=axis0.unit();
                minz=maxz=y.p[0].z;
            }
            for(auto p:y.p){
                minz=min(minz,p.z);maxz=max(maxz,p.z);
                p.z=0.;max_radius=max(max_radius,(p.unit()-axis0).norm2());
            }
            ++intersecting;
        }
        zones.push_back(t);
        return true;
    }
    // Project onto the new plane in its intersection with all earlier halfspaces.
    bool bound(const Axis& z,V& q) const {
        q=z.n*z.h;
        for(int i=0;i<int(stack.size());i++){
            const auto& a=*stack[i];
            if(a.n.dot(q)>=a.h-1.e-12)continue;
            V w=z.n.cross(a.n);
            double l=w.norm2();
            if(l<1.e-24)return false;
            V x=z.n*z.h+w.cross(z.n)*((a.h-z.h*a.n.dot(z.n))/l);
            if(x.norm2()>=best2)return false;
            V u=w*(1./std::sqrt(l));
            double lo=-radius,hi=radius;
            for(int j=0;j<i;j++){
                const auto& b=*stack[j];
                double e=b.h-b.n.dot(x),f=b.n.dot(u);
                if(f>1.e-13)lo=max(lo,e/f);
                else if(f< -1.e-13)hi=min(hi,e/f);
                else if(e>1.e-12)return false;
                if(hi<lo-1.e-12)return false;
            }
            q=x+u*max(lo,min(hi,0.));
        }
        return q.norm2()<best2;
    }
    void search(V x){
        if(++count>500000||stack.size()>150)throw std::runtime_error("branch budget");
        deepest=max(deepest,int(stack.size()));
        const Cell* block=nullptr;double depth=2.e-11;
        for(const auto& c:zones){
            double gap=1.e9;
            for(int i=0;i<c.m;i++){
                const auto& h=c.plane[i];
                gap=min(gap,h.h-x.dot(h.n));
                if(gap<=depth)break;
            }
            if(gap>depth){block=&c;depth=gap;}
        }
        if(!block){solution=stack;best=x;best2=x.norm2();return;}
        struct Next {double l;V p;const Axis* a;};
        Next choices[34];int k=0;
        for(int j=0;j<block->m;j++){
            const Axis& e=block->plane[j];
            if(e.h>0.&&e.h*e.h>=best2)continue;
            V q;if(!bound(e,q))continue;
            int slot=k++;
            while(slot>0 && choices[slot-1].l>q.norm2()){choices[slot]=choices[slot-1];--slot;}
            choices[slot]={q.norm2(),q,&e};
        }
        for(int i=0;i<k&&choices[i].l<best2;i++){
            auto& c=choices[i];
            stack.push_back(c.a);search(c.p);stack.pop_back();
        }
    }
    // Locate each active facet of the configuration obstacle in physical space.
    // The motion that separates the pair is a translation of B by best.
    V position(Scene& s,const Axis& q){
        auto a=s.worldA(q.ia),b=s.worldB(q.ib);
        for(auto& x:a.p)x=x-best;
        V result{};double near=1.e9;
        auto keep=[&](V p,V r){
            double d=(p-r).norm2();
            if(d<near){near=d;result=(p+r+best)*.5;}
        };
        auto face=[&](V p,const Scene::Tri& m){
            V r=p-m.n*m.n.dot(p-m.p[0]);
            for(int i=0;i<3;i++)
                if(m.n.cross(m.edge(i)).dot(r-m.p[i])< -1.e-12)return;
            keep(p,r);
        };
        auto segment=[&](V p,V r,V v){
            keep(p,r+v*min(1.,max(0.,v.dot(p-r)/v.norm2())));
        };
        for(int i=0;i<3;i++){
            face(a.p[i],b);face(b.p[i],a);
            for(int j=0;j<3;j++){
                V p=a.p[i],v=a.edge(i),r=b.p[j],u=b.edge(j),w=v.cross(u),t=r-p;
                segment(p,r,u);segment(r,p,v);
                if(w.norm2()<1.e-25)continue;
                double pa=t.cross(u).dot(w)/w.norm2(),pb=t.cross(v).dot(w)/w.norm2();
                if(pa>=0.&&pa<=1.&&pb>=0.&&pb<=1.)keep(p+v*pa,r+u*pb);
            }
        }
        p_error=max(p_error,std::sqrt(near));
        return result;
    }
    Point response(Scene& s){
        if(best2<1.e-22)return {};
        double d=std::sqrt(best2);V n=best*(1./d);
        std::vector<const Axis*> active;
        for(auto h:solution)if(std::abs(h->n.dot(best)-h->h)<1.e-9)active.push_back(h);
        // KKT coefficients for the normal displacement. At most three
        // independent planes suffice in translation space.
        std::array<double,3> alpha{};
        std::array<const Axis*,3> axis{};
        auto use=[&](int count,const Axis* a,const Axis* b,const Axis* c,double x,double y,double z){
            if(min(x,min(y,z))< -1.e-8)return;
            V w=a->n*x;
            if(b)w=w+b->n*y;
            if(c)w=w+c->n*z;
            if((w-n).norm2()>1.e-16)return;
            axis={a,b,c};alpha={x,y,z};used=count;
        };
        for(auto a:active)if(!used)use(1,a,nullptr,nullptr,1.,0.,0.);
        for(auto a:active)for(auto b:active)if(!used){
            V v=a->n.cross(b->n);double l=v.norm2();
            if(l>1.e-20)use(2,a,b,nullptr,n.cross(b->n).dot(v)/l,a->n.cross(n).dot(v)/l,0.);
        }
        if(!used)for(auto a:active)for(auto b:active)for(auto c:active)if(!used){
            double det=a->n.dot(b->n.cross(c->n));
            if(std::abs(det)>1.e-12)use(3,a,b,c,n.dot(b->n.cross(c->n))/det,
                    n.dot(c->n.cross(a->n))/det,n.dot(a->n.cross(b->n))/det);
        }
        if(!used)throw std::runtime_error("no supporting translation");
        V p{},moment{};double weight=0.;
        for(int i=0;i<used;i++){
            V r=position(s,*axis[i]);
            p=p+r*alpha[i];weight+=alpha[i];moment=moment+r.cross(axis[i]->n)*alpha[i];
        }
        p=p*(1./weight);
        p=p+n.cross(moment-p.cross(n));
        // The part of the generalized moment parallel to n is not
        // representable by moving the contact point. Keep it in the normal
        // Jacobian of a multi-facet reaction. Zero below roundoff only.
        signed_arm=moment.dot(n);
        if(used==1||std::abs(signed_arm)<64.*2.220446049250313e-16*std::sqrt(p.norm2()))
            signed_arm=0.;
        twist_residual=std::sqrt((moment-p.cross(n)-n*signed_arm).norm2());
        if(p_error>1.e-6)throw std::runtime_error("unresolved physical witness");
        return {-d,p,n,{axis[0]->ia,axis[0]->ib,4}};
    }
    bool solve(Scene& s,int ka,int kb){
        max_radius=zspan=width=p_error=twist_residual=signed_arm=0.;intersecting=used=0;
        zones.clear();solution.clear();stack.clear();
        best2=radius*radius;best={};count=0;deepest=0;
        const int mb=s.B.f.size()/3;
        const V v{radius+1.e-8,radius+1.e-8,radius+1.e-8};
        for(int i=ka*int(s.A.f.size()/3);i<(ka+1)*int(s.A.f.size()/3);i++){
            auto a=s.worldA(i);
            Box q;for(auto u:a.p)q.add(u);
            s.faces.query({q.lo-v,q.hi+v},0,[&](int j){
                if(j/mb==kb)add(a,s.worldB(j),i,j);
            });
        }
        zspan=maxz-minz;width=std::sqrt(max_radius);
        search({});
        return best2<radius*radius;
    }
};
}

#include "axis_filter.hpp"
#pragma once
#include "axis_filter.hpp"
#include <vector>
#include <array>
#include <limits>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
// Diagnostic shadow model. Static mesh vertices stay in the original model.
namespace guide_bvh {
using P=std::array<double,3>;
struct Box{
 P lo{1e9,1e9,1e9},hi{-1e9,-1e9,-1e9};
 void add(const P& p){for(int k=0;k<3;k++){lo[k]=std::min(lo[k],p[k]);hi[k]=std::max(hi[k],p[k]);}}
 bool apart(const Box& b)const{
   // Absolute margin in the mm model, in addition to zero registered geom margins.
   constexpr double gap=.001;
   return hi[0]+gap<b.lo[0] || hi[1]+gap<b.lo[1] || hi[2]+gap<b.lo[2] ||
           lo[0]>b.hi[0]+gap || lo[1]>b.hi[1]+gap || lo[2]>b.hi[2]+gap;
 }
};
struct Key{int id=-1;std::vector<P> v;Box box;};
struct Wall{int i,id;Box box;};
struct Prune {
 const mjModel* orig=nullptr;int socket=-1,plug=-1,start=0,n=0;
 std::vector<int> child,link;
 std::vector<Wall> rows;
 std::vector<Key> keys;
 bool available=false;
 long long calls=0,retained=0;
 bool init(const mjModel* m,separating::Cylinder& h){
    orig=m;socket=h.shell;
    if(socket<0||h.pilot<0||m->npair||m->opt.enableflags||m->opt.disableflags||m->nflex||m->nq!=30)return false;
    plug=m->geom_bodyid[h.pilot];start=m->body_bvhadr[socket];n=m->body_bvhnum[socket];
    if(start<0||n<3||n+start>m->nbvhstatic)return false;
    for(int i=0;i<m->ngeom;i++){
      if(m->geom_margin[i]!=0.||m->geom_gap[i]!=0.)return false;
      if(!(m->geom_conaffinity[i]&1)||i==h.pilot)continue;
      if(m->geom_bodyid[i]!=plug||m->geom_type[i]!=mjGEOM_MESH)return false;
      Key key;key.id=i;key.v=h.samples(i);if(key.v.empty())return false;
      keys.emplace_back(std::move(key));
    }
    if(keys.size()!=5)return false;
    link.resize(n);
    for(int j=0;j<n;j++){
       int id=m->bvh_nodeid[start+j];link[j]=j;
       if(id<0){
         for(int k=0;k<2;k++)if(m->bvh_child[2*(start+j)+k]<=j||m->bvh_child[2*(start+j)+k]>=n)return false;
         continue;
       }
       if(id>=m->ngeom||m->geom_bodyid[id]!=socket)return false;
       if(m->geom_contype[id]!=1||m->geom_conaffinity[id]!=0)continue;
       const auto f=h.samples(id);if(f.empty())return false;
       Wall z{j,id,{}};for(auto x:f)z.box.add(x);rows.push_back(z);
    }
    child.assign(m->bvh_child,m->bvh_child+2*m->nbvh);
    return rows.size()==930;
 }
 bool advance(const mjModel* m,mjData* d,separating::Cylinder& h) {
   if(h.model!=m||h.data!=d||h.time_stamp!=d->time||h.active!=&h||d->threadpool)return false;
   if(!orig)available=init(m,h);
   if(!available||orig!=m)return false;
   const double *R=d->xmat+9*socket,*B=d->xmat+9*plug;
   double shift[3],t[3],U[9];mju_sub3(shift,d->xpos+3*plug,d->xpos+3*socket);
   mju_mulMatTVec3(t,R,shift);mju_mulMatTMat(U,R,B,3,3,3);
   for(auto& k:keys){
     k.box=Box{};
     for(auto& a:k.v){
       P p;mju_mulMatVec3(p.data(),U,a.data());mju_addTo3(p.data(),t);
       for(auto x:p)if(!std::isfinite(x)||std::abs(x)>1e5)return false;
       k.box.add(p);
     }
   }
   int live=0;
   // Existing support test against the pilot, conservative AABB against each key.
   for(const auto& r:rows){
      const auto& v=h.planes[r.id];bool skip=false;
      if(v.r>0.){
         double axial=v.x*h.u+v.y*h.v;
         double high=v.x*h.x+v.y*h.y+std::max(h.front*axial,h.back*axial);
         if(high+.0005<v.r){
            skip=true;
            for(auto& k:keys)if(!r.box.apart(k.box)){skip=false;break;}
         }
      }
      link[r.i]=skip?-1:r.i;live+=!skip;
   }
   // Collapse empty branches retaining leaf indices, original boxes and order.
   for(int j=n-1;j>=0;j--){
      if(m->bvh_nodeid[start+j]>=0)continue;
      int slot=2*(j+start);int a=link[m->bvh_child[slot]],b=link[m->bvh_child[slot+1]];
      if(a<0||b<0){link[j]=std::max(a,b);continue;}
      link[j]=j;child[slot]=a;child[slot+1]=b;
   }
   if(link[0]!=0)return false;
   calls++;retained+=live;return true;
 }
 void step1(const mjModel* m,mjData* d,separating::Cylinder& h){
    if(mjcb_contactfilter!=separating::Cylinder::filter||!advance(m,d,h)){mj_step1(m,d);return;}
    mjModel shadow=*m;shadow.bvh_child=child.data();
    struct ModelGuard{
      separating::Cylinder& h;const mjModel* old;
      explicit ModelGuard(separating::Cylinder& filter,const mjModel* newer):h(filter),old(h.model){h.model=newer;}
      ~ModelGuard(){h.model=old;}
    } guard(h,&shadow);
    mj_step1(&shadow,d);
 }
};
}

#include <cstdlib>
#include "transit.cpp"
#include "empty.hpp"
#include "wrist.hpp"
#include "insert_load.hpp"
namespace mating {
using namespace research;
using namespace held;
using threaded::V;
using threaded::Xform;
inline V3 to3(V v){return {v.x,v.y,v.z};}
inline V ve(V3 v){return {v[0],v[1],v[2]};}
inline Xform tf(const Pose& f){
    auto& r=f.r;return {{r[0],r[3],r[6]},{r[1],r[4],r[7]},{r[2],r[5],r[8]},ve(f.p)};
}
inline double dot3(V3 a,V3 b){return mju_dot3(a.data(),b.data());}
struct Meter {
    int n=0;
    double normal=0.,peak=0.,gap=1e6;
    V3 force{},moment{};
    void add(V3 p,V3 f,double load,double dist){
        normal+=load;peak=max(load,peak);force=plus(force,f);n++;
        gap=min(gap,dist);moment=plus(moment,cross(p,f));
    }
};
enum Group {ITEM,NUT,GUIDE,THREAD,STOP,BAND,SEAL,OTHER,PAWL,THRUST,BORE,CLIP,GROUPS};
struct Readout {
    Meter group[GROUPS];
    V3 body{},ring{},z{},r{};
    int unknown=0;
    const Meter& operator[](Group g)const{return group[g];}
};
// Preserve the initial lookup bound and the independent B4 limit. Verify deep motion geometrically.
struct ModelScene : threaded::Scene {
    static constexpr double legacy_depth=.020;
    static constexpr double lookup_depth=.080;
    // One bit per pair of finite starts. Continue on that local overlap
    // until it actually clears. No motion target is conveyed to the arm.
    unsigned int engaged_starts=0;
    envelope::Search exact;
    struct Report {
        int a,b,branches,planes,triangles,removed;
        threaded::Point force;
        double error,twist,chord,zspan,pitch;
    };
    std::array<Report,9> events{};
    int reports=0;
    double original_min=0.;
    bool confirmed=false,checked_order=false;
    static int component(const threaded::Mesh& m,int type,int id){
        int v=type==0?id:type==2?m.e.at(id).a:m.f.at(id).i[0];
        return v/int(m.p.size()/3);
    }
    int group(const threaded::Point& q) const{
        const auto h=q.h;
        if(h.kind==4)return 3*component(A,1,h.a)+component(B,1,h.b);
        return 3*component(A,h.kind,h.a)+component(B,h.kind==0?1:h.kind==1?0:h.kind,h.b);
    }
    double pitch(const threaded::Point& q)const{
        if(q.h.kind!=4)return 0.;
        for(int j=0;j<reports;j++){
            const auto& e=events[j];
            if(e.a*3+e.b==group(q))return e.pitch;
        }
        throw std::runtime_error("missing normal wrench");
    }
    void scan(const threaded::Xform& t){
        threaded::Scene::scan(t);
        reports=0;confirmed=false;original_min=min_d;
        if(!engaged_starts&&min_d>=-legacy_depth)return;
        if(!checked_order){
            for(const threaded::Mesh* m:{&A,&B}){
                if(m->p.size()%3 || m->f.size()%3)throw std::runtime_error("expected three separate starts");
                for(size_t i=0;i<m->f.size();i++)for(int j:m->f[i].i)
                    if(j/(m->p.size()/3)!=i/(m->f.size()/3))throw std::runtime_error("start order");
            }
            checked_order=true;
        }
        if(!cross.active||cross.orphan||cross.active!=cross.projected||cross.active!=cross.covered){
            if(min_d< -legacy_depth)throw std::runtime_error("deep contact without a resolved intersection");
            engaged_starts=0;return;
        }
        // A point projection outside the old domain can request an exact
        // solve, but may never directly apply a deep pressure.
        for(const auto& q:contacts)if(q.d< -legacy_depth)engaged_starts|=1u<<group(q);
        if(!engaged_starts)return;
        for(int key=0;key<9;key++){
            unsigned int bit=1u<<key;
            if(!(engaged_starts&bit))continue;
            exact.radius=lookup_depth;
            if(!exact.solve(*this,key/3,key%3))
                throw std::runtime_error("no separation inside B4 geometric search domain");
            // Keep the same quadrature unit used for a local material patch:
            // at most one twelfth turn and one half pitch. No distant turn
            // or distributed bearing area can be collapsed into this force.
            if(exact.max_radius>2.-2.*std::cos(M_PI/12.) || exact.zspan>7.62/6.)
                throw std::runtime_error("distributed patch outside local separation test");
            const auto q=exact.response(*this);
            if(exact.twist_residual>1.e-6 || !std::isfinite(exact.twist_residual))
                throw std::runtime_error("unrepresented contact couple");
            int n=0,slot=-1;
            for(int i=0;i<int(contacts.size());i++){
                auto& old=contacts[i];
                if(old.d>0.||group(old)!=key)continue;
                if(slot<0)slot=i;
                old=threaded::Point{};++n;
            }
            if(q.d<0.){
                if(slot<0)contacts.push_back(q);else contacts[slot]=q;
            }else engaged_starts&=~bit;
            events[reports++]={key/3,key%3,int(exact.count),exact.used,exact.intersecting,n,q,
                exact.p_error,exact.twist_residual,exact.width,exact.zspan,exact.signed_arm};
        }
        min_d=-cross.depth;
        double deepest=0.;
        for(const auto& q:contacts){
            min_d=std::min(min_d,q.d);
            if(q.h.kind==4)deepest=std::min(deepest,q.d);
            else if(q.d< -legacy_depth)throw std::runtime_error("outside local contact support");
        }
        if(min_d<=-lookup_depth)throw std::runtime_error("independent B4 limit reached");
        confirmed=deepest< -legacy_depth && min_d>=deepest-1.e-9;
    }
};
    // At the intersection of two obstacle facets, d(gap)/d(rotation)
    // may have a component parallel to the contact normal. This belongs
    // to the same normal constraint, not to a separate friction force.
    inline void normal_pitch(const mjModel* m,mjData* d,const mjContact& c,double pitch){
        if(mj_isSparse(m)||c.efc_address<0 || m->nv>64 ||
           m->body_weldid[m->geom_bodyid[c.geom[0]]]!=0)
            throw std::runtime_error("expected dense Jacobian and fixed socket");
        double rotation[3*64],spin[64];
        mj_jacBody(m,d,nullptr,rotation,m->geom_bodyid[c.geom[1]]);
        mju_mulMatTVec(spin,rotation,c.frame,3,m->nv);
        mju_addToScl(d->efc_J+c.efc_address*m->nv,spin,pitch,m->nv);
    }
struct Plant {
    separating::Cylinder filter;
    guide_bvh::Prune guide_search;
    mjModel *m; mjData *d;
    Topology sys;
    Tether wire;
    Servo servo;
    Pose sock,socket_inv,body,ring,hand;
    int shell_id,ring_id,plug_id;
    int first=-1;coupling::Inside inside;
    // Capacity only. No contacts bypass the checks inside add().
    static constexpr size_t capacity=2048;
    std::array<int,capacity> kind;
    ModelScene mesh;
    // Optional write-only diagnostics, recorded outside all controllers.
    std::ofstream m2log,range_log;
    Readout row;
    double mu=article::thread_mu;
    int insert=0,elastic_start=0;
    bearing::Profile interface;
    bearing::Pack pack;
    double spring[capacity]{},damper[capacity]{};
    std::array<std::array<uint64_t,2>,capacity> pins;
    // Unlike the metal threads these thin spring contacts have an independent
    // compliance in the plane of contact. Coefficients are shared with the
    // coaxial model. One strip = 1/36 total. One jaw = half of one contact pair.
    static constexpr int memory0=140;
    int patch_id[capacity]{};
    static double shearRate(int channel){
        if(channel<0||channel>=bearing::Pack::count_shear)
            throw std::runtime_error("unknown sliding patch");
        return channel<bearing::Pack::strips?350000./36.:50000.;
    }
    static constexpr int stored=memory0+3*bearing::Pack::count_shear;
    // Socket-frame stretch in mm. Resolution of a tilted normal uses the
    // non-expanding orthogonal projection of the old stretch into the tangent.
    // Observe tangential work on the velocity actually integrated by MuJoCo.
    double tangential_work[2]{},delta_energy[2]{},cone_error=0.,projection_error=0.;
    double peak_step_creation[2]{},shear_energy[2]{},open_force=0.;
    int contacts_shear=0;
    std::vector<double> sv;
    void remember(){
        if(m->nuserdata!=stored)throw std::runtime_error("tangential state size");
        auto* old=d->userdata+memory0;
        std::array<unsigned char,bearing::Pack::count_shear> use{};
        const double dt=sys.dt;
        auto local=[&](int j){return j<bearing::Pack::strips?0:1;};
        for(int i=0;i<2;i++)tangential_work[i]=delta_energy[i]=peak_step_creation[i]=shear_energy[i]=0.;
        projection_error=cone_error=open_force=0.;contacts_shear=0;
        if(insert&&d->ncon>elastic_start){
            sv.resize(d->nefc);mj_mulJacVec(m,d,sv.data(),d->qvel);
            for(int i=elastic_start;i<d->ncon;++i){
                if(kind[i]!=CLIP&&kind[i]!=BAND)continue;
                const auto& z=d->contact[i];int j=z.efc_address,slot=patch_id[i];
                const double rate=shearRate(slot);
                const int type=local(slot);
                if(j<0||z.dim!=3||use[slot]++)throw std::runtime_error("duplicate or missing traction row");
                double* shear=old+3*slot;const auto f=d->efc_force+j;double buf[3]={};
                const double original=.5e-6*rate*mju_dot3(shear,shear);
                ++contacts_shear;
                const double cap=z.friction[0]*std::max(0.,f[0]);
                const double norm=std::hypot(f[1],f[2]);
                if(f[0]<=0.)open_force=std::max(open_force,.001*norm);
                cone_error=std::max(cone_error,.001*(norm-cap));
                double pred[2];
                for(int l=1;l<=2;l++){
                    const auto t=z.frame+3*l;const auto v=sv[j+l];
                    pred[l-1]=-rate*(mju_dot3(shear,t)+dt*v);
                    mju_addToScl3(buf,t,-f[l]/rate);
                }
                const double proj=cap/std::max(std::max(cap,1.e-16),std::hypot(pred[0],pred[1]));
                projection_error=std::max(projection_error,.001*std::hypot(f[1]-proj*pred[0],f[2]-proj*pred[1]));
                mju_copy3(shear,buf);
                const double updated=.5e-6*rate*mju_dot3(shear,shear);
                const double work=dt*1.e-6*(f[1]*sv[j+1]+f[2]*sv[j+2]);
                tangential_work[type]+=work;delta_energy[type]+=updated-original;
                shear_energy[type]+=updated;
                peak_step_creation[type]=std::max(peak_step_creation[type],updated-original+work);
            }
        }
        // A separated pair carries neither shear nor elastic energy.
        for(int i=0;i<bearing::Pack::count_shear;i++)if(!use[i]){
            double* y=old+3*i;
            delta_energy[local(i)]-=.5e-6*shearRate(i)*mju_dot3(y,y);mju_zero3(y);
        }
    }
    int loaded=0;
    double pawl_error=0.;
    // The insert and the annular seat belong to the plug body.
    // The entire body fits in a sphere hypot(24,31) about its datum.
    // The entire receptacle is inside a cylinder hypot(23,23).
    // This is a sufficient disjointness proof in the socket frame.
    // It does not replace the separate finite thread mesh or guide collisions.
    static bool outside_both(const Pose& rel){
        const double reach=std::hypot(24.,31.)+std::hypot(23.,23.);
        return (rel.p[0]*rel.p[0]+rel.p[1]*rel.p[1])>reach*reach;
    }
    void detail(const Pose& rel){
        elastic_start=d->ncon;
        if(!insert)return;
        pack.reset();
        // Save 128 independent lip-path flags with the dynamic state.
        // Reloading a motion or taking a trace block must not reset rubber history.
#ifndef S5_CELL_STATION
        if(m->nuserdata!=stored)throw std::runtime_error("lip state contract");
        for(int i=0;i<128;i++)interface.reversed[i]=d->userdata[coupling::Inside::channels+i]!=0.;
#endif
        if(outside_both(rel)){
            // Zero the response and lip flags on genuine separation.
            // remember() discharges any remaining tangential storage.
            interface.band_radial=interface.band_elastic=interface.band_offset=interface.band_station=0.;
            interface.band_count=0;
            std::fill_n(interface.reversed,128,false);
        }else interface.contacts(rel,pack);
#ifndef S5_CELL_STATION
        for(int i=0;i<128;i++)d->userdata[coupling::Inside::channels+i]=interface.reversed[i]?1.:0.;
#endif
        pack.submit([&](bearing::Source s,V3 p,V3 n,double gap,double k,double c,std::array<uint64_t,2> mask){
            if(!(insert & (1<<int(s))))return;
            if(d->ncon>=int(kind.size()))throw std::runtime_error("too many contact groups");
            auto type=s==bearing::BAND?BAND:s==bearing::BORE?BORE:s==bearing::CLIP?CLIP:SEAL;
            patch_id[d->ncon]=pack.emitting;
            pins[d->ncon]=mask;
            spring[d->ncon]=k;
            damper[d->ncon]=c;
            const double friction=type==BAND?article::band_mu:type==CLIP?article::shaft_mu:type==SEAL?0.:article::bore_mu;
            add(type,plug_id,sock.apply(p),map3(sock.r,n),gap,friction);
        });
    }
    // Backward Euler for a compressible metal interface. Working distances
    // are in mm, rigid masses in kg. K [kg/s^2] = K [N/mm] * 1000.
    // lambda = max(0, -K*g - (K*dt+C)*v_next - C*max(g,0)/dt)
    // for the pure normal problem. The cone projects onto feasible forces.
    // No damping is incurred during the part of a step before contact.
    // A proximity margin only makes candidates available. It is not a spring.
    double screw_arm[capacity]{};
    void metal_rows(){
        const double dt=sys.dt;
        const double mt=m->body_mass[m->geom_bodyid[ring_id]];
        const double mc=m->body_mass[m->geom_bodyid[plug_id]];
        for(int i=inside.end;i<elastic_start;i++){
            if(kind[i]!=THREAD && kind[i]!=STOP&&kind[i]!=OTHER)continue;
            auto& z=d->contact[i];const int j=z.efc_address;
            if(j<0||d->efc_type[j]!=(z.dim==1?mjCNSTR_CONTACT_FRICTIONLESS:mjCNSTR_CONTACT_ELLIPTIC))
                throw std::runtime_error("missing metal constraint");
            // Same total coaxial stiffness and damping ratio as the reduced
            // experiment. Share the thread stiffness across one circumference
            // (nqring sectors). Further spatially distinct turns act in parallel.
            const bool flank=kind[i]==THREAD||kind[i]==OTHER;
            if(flank && screw_arm[i]!=0.)normal_pitch(m,d,z,screw_arm[i]);
            const double scale=flank?double(threaded::nqring):32.;
            const double K=1000.*(flank?article::k_thread:article::k_stop);
            const double C=2.*article::damping_ratio*std::sqrt(K*(flank?mt:mc));
            const double Rn=scale/(dt*(K*dt+C)), Rt=.001;
            d->efc_margin[j]=0.;
            for(int l=0;l<z.dim;l++){
                const double R=l?Rt:Rn;
                d->efc_R[j+l]=R;d->efc_D[j+l]=1./R;
                auto *kb=d->efc_KBIP+4*(j+l);
                kb[0]=l?0.:(z.dist>0.?1./(dt*dt):K*Rn/scale)/kb[2];
                kb[1]=1./dt;
                d->efc_diagApprox[j+l]=R*kb[2]/(1.-kb[2]);
            }
            z.mu=z.friction[0]*std::sqrt(Rt/Rn);
        }
    }
    #define J35_RESOLVE_METAL
    // De Saxce correction in MuJoCo acceleration units. A difference form
    // avoids subtracting a full tangential speed during static friction.

    int last_iterations=0;
    double last_miss_N=0.;
    void metal_slip(){
        for(int i=inside.end;i<elastic_start;++i)
            if(kind[i]!=THREAD&&kind[i]!=STOP&&kind[i]!=OTHER)throw std::runtime_error("metal order");
        const double axis[3]={sock.r[2],sock.r[5],sock.r[8]};
        inside.prepare_pressure(m,d,elastic_start,last_iterations,last_miss_N,kind.data(),CLIP,axis,BAND);
    }
    #define J35_FINAL_BALANCE
    // At the final iterate the native implicit integrator advances from
    // (f_smooth + J'lambda), not from the optimization variable a.
    // Polish a only when this difference would perturb the metal law.
    // r = f_smooth + J^T lambda - M a  (kg mm / s^2 in translation).
    // ||D_n J_n M^{-1} r||_1 / 1000 measures the 1-step change in
    // the unilateral spring/damper loads, in N, prior to truncation.
    // Geometry, material laws and controller commands are unchanged.
    std::vector<double> hess,ma,rhs,step_delta,jar,draw,dx;
    double projection_residual(){
        const int n=m->nv;
        ma.resize(n);rhs.resize(n);step_delta.resize(n);jar.resize(d->nefc);
        mj_mulM(m,d,ma.data(),d->qacc);
        for(int x=0;x<n;x++)rhs[x]=d->qfrc_smooth[x]+d->qfrc_constraint[x]-ma[x];
        mj_solveM(m,d,step_delta.data(),rhs.data(),1);
        mj_mulJacVec(m,d,jar.data(),step_delta.data());
        double total=0.;
        for(int i=inside.thrust;i<elastic_start;i++){
            const int a=d->contact[i].efc_address;
            if(a<0)throw std::runtime_error("missing contact in velocity check");
            const double bound=.001*std::abs(jar[a])*d->efc_D[a];
            if(!std::isfinite(bound))throw std::runtime_error("invalid force projection");
            total+=bound;
        }
        return total;
    }
    void balance(){
        if(inside.thrust>=elastic_start)return;
        // 1/100 of the outer sliding-load iteration tolerance.
        constexpr double tol=1.e-6;
        if(projection_residual()<=tol)return;
        if(mj_isSparse(m))throw std::runtime_error("requires dense reduced model");
        const int nv=m->nv;
        hess.resize(nv*nv);draw.resize(nv);
        auto update=[&](){
            mj_mulJacVec(m,d,jar.data(),d->qacc);
            mju_subFrom(jar.data(),d->efc_aref,d->nefc);
            mj_constraintUpdate(m,d,jar.data(),nullptr,1);
            return projection_residual();
        };
        double remaining=update();
        for(int j=0;j<6 && remaining>tol;j++){
            // Exact Hessian of the current local contact mode.
            mj_fullM(m,hess.data(),d->qM);
            for(int a=0;a<d->nefc;a++){
                const int state=d->efc_state[a];
                if(state!=mjCNSTRSTATE_QUADRATIC&&state!=mjCNSTRSTATE_CONE)continue;
                const auto* c=state==mjCNSTRSTATE_CONE?d->contact+d->efc_id[a]:nullptr;
                const int size=c?c->dim:1;
                const auto* J=d->efc_J+a*nv;
                for(int i=0;i<size;i++){
                    if(c)mju_mulMatTVec(ma.data(),J,c->H+i*size,size,nv);
                    else mju_scl(ma.data(),J,d->efc_D[a],nv);
                    for(int q=0;q<nv;q++)if(J[i*nv+q]!=0.)
                        mju_addToScl(hess.data()+q*nv,ma.data(),J[i*nv+q],nv);
                }
                a+=size-1;
            }
            if(mju_cholFactor(hess.data(),nv,mjMINVAL)!=nv)throw std::runtime_error("singular polish");
            mju_cholSolve(step_delta.data(),hess.data(),rhs.data(),nv);
            mju_copy(draw.data(),d->qacc,nv);
            // Try a full Newton step. Backtrack on a contact-mode change.
            double prev=remaining;
            dx=step_delta;
            double scale=1.;
            for(int line=0;line<=6;line++,scale*=.5){
                mju_addScl(d->qacc,draw.data(),dx.data(),scale,nv);
                remaining=update();
                if(remaining<prev)break;
            }
            if(!(remaining<prev)){
                mju_copy(d->qacc,draw.data(),nv);update();break;
            }
        }
    }
    void balanced_step(){
        if(inside.thrust>=elastic_start){mj_step2(m,d);return;}
        mj_fwdActuation(m,d);mj_fwdAcceleration(m,d);mj_fwdConstraint(m,d);
        balance();
        mj_sensorAcc(m,d);mj_checkAcc(m,d);
        if(m->opt.enableflags&mjENBL_FWDINV)mj_compareFwdInv(m,d);
        if(m->opt.integrator==mjINT_IMPLICITFAST || m->opt.integrator==mjINT_IMPLICIT)mj_implicit(m,d);
        else mj_Euler(m,d);
    }

    void solve(bool compact){
        if(compact||d->ncon!=first){
            mj_makeConstraint(m,d); inside.tune(m,d); metal_rows();
            for(int k=elastic_start;k<d->ncon;k++){
                auto& z=d->contact[k];int j=z.efc_address;
                if(j<0 || d->efc_type[j]!=(z.dim==1?mjCNSTR_CONTACT_FRICTIONLESS:mjCNSTR_CONTACT_ELLIPTIC))throw std::runtime_error("interface contact missing");
                // Per-point spring rate in N/m. Grouped pressures preserve their load and centre.
                double weight=1.;
                if(kind[k]==CLIP)weight=std::max(1.,spring[k]/(1000.*article::jaw_k));
                if(kind[k]==SEAL)weight=std::max(1.,spring[k]/10000.);
                const double rn=10000./weight;
                const double dt=sys.dt;
                // A separate constant-speed gauge measures the fully sliding
                // envelope, with zero history and prescribed nonzero velocity.
#ifdef S5_CELL_STATION
                const bool memory=false;
#else
                const bool memory=kind[k]==BAND||kind[k]==CLIP;
#endif
                const double rt=memory?1./(shearRate(patch_id[k])*dt*dt):.001/weight;
                if(memory){
                    const auto* prev=d->userdata+memory0+3*patch_id[k];
                    for(int l=1;l<3;l++)d->efc_pos[j+l]=mju_dot3(prev,z.frame+3*l);
                }
                for(int l=0;l<z.dim;l++){
                    double r=l?rt:rn;
                    d->efc_R[j+l]=r; d->efc_D[j+l]=1./r;
                    auto* kb=d->efc_KBIP+4*(j+l);
                    kb[0]=l?(memory?1./(dt*dt*kb[2]):0.):spring[k]*rn/kb[2];
                    kb[1]=l?1./sys.dt:damper[k]*rn;
                    d->efc_diagApprox[j+l]=r*kb[2]/(1.-kb[2]);
                }
                z.mu=z.friction[0]*std::sqrt(rt/rn);
            }
            mj_island(m,d);mj_transmission(m,d);mj_projectConstraint(m,d);mj_fwdVelocity(m,d);
        }
        metal_slip();balanced_step();log_inlet();remember();inside.save_stretch(m,d);inside.record(m,d);
    }
    Plant(mjModel* model,mjData* live,mjModel* fk,mjData* dd,double* line,const char* asset):
        m(model),d(live),sys(model),wire(line),servo(fk,dd,live) {
        if(sys.hz%1920!=0||m->nq!=30||m->nv!=29||sys.ring<0)throw std::runtime_error("topology");
        mesh.init(asset);mesh.timed=true;
        if(const char* path=std::getenv("B4_M2_TRACE")){
            m2log.exceptions(std::ios::badbit|std::ios::failbit);
            m2log.open(path,std::ios::binary);
        }
        auto find=[&](const char* s){return mj_name2id(m,mjOBJ_GEOM,s);};
        shell_id=find("wall0");ring_id=find("nut_bound");plug_id=find("pilot");
        if(std::min({shell_id,ring_id,plug_id})<0)throw std::runtime_error("contacts");
        servo.bounds.enabled=false;servo.motor_rate=0.;
        mj_kinematics(m,d);
        sock=Pose::body(d,sys.shell);socket_inv=sock.inverse();
    }
    // Supply both tangent directions explicitly. The two geoms select the two
    // rigid bodies. Other collision geometry and collision masks are unaltered.
    void add(Group g,int geom,V3 p,V3 n,double gap,double friction,double margin=0.,
             double tc=.0016,double imp=.996,double width=.02){
        if(gap>margin)return;
        if(d->ncon>=int(kind.size()))throw std::runtime_error("contact workspace");
        kind[d->ncon]=int(g);
        mjContact c{};
        c.dist=gap;c.includemargin=margin;c.dim=friction>0.?3:1;c.efc_address=-1;
        c.geom1=c.geom[0]=shell_id;c.geom2=c.geom[1]=geom;
        c.flex[0]=c.flex[1]=c.elem[0]=c.elem[1]=c.vert[0]=c.vert[1]=-1;
        std::copy_n(p.data(),3,c.pos);
        std::copy_n(n.data(),3,c.frame);
        V3 axis=std::abs(n[2])<.85?V3{0.,0.,1.}:V3{1.,0.,0.};
        auto a=cross(axis,n);mju_normalize3(a.data());auto b=cross(n,a);
        std::copy_n(a.data(),3,c.frame+3);std::copy_n(b.data(),3,c.frame+6);
        c.friction[0]=c.friction[1]=friction;
        c.friction[2]=.01;c.friction[3]=c.friction[4]=.001;
        c.solimp[0]=imp;c.solimp[1]=max(.999,imp);c.solimp[2]=width;c.solimp[3]=.5;c.solimp[4]=2.;
        c.solref[0]=tc;c.solref[1]=1.;
        if(mj_addContact(m,d,&c))throw std::runtime_error("MuJoCo contact buffer full");
    }
    // Numerical relaxation of the stiff metal thread contact only.
    static constexpr double thread_time_s=.0004;
    // These are solver diagnostics. The physical model alone sees the mesh.
    int nthread=0,nsheet=0;
    double normal_error=0.;
    // A second triangle pair protects the smooth inlet ring if a tilted
    // shell catches a crest. Independent of working flank engagement.
    threaded::Scene inlet;
    bool inlet_ready=false;
    int inlet_first=0,inlet_after=0;
    double inlet_clear=1.e6;
    void build_inlet(){
        // Exact outer-thread mesh A. Revolve the plain front band in the
        // same pitch mesh frame as B, not in the gripper's world frame.
        inlet.A=mesh.A;
        std::stringstream binary(std::ios::in|std::ios::out|std::ios::binary);
        constexpr int arcs=720,profile=5;
        const double rs[profile][2]={{21.0693,1.5494},{22.14,1.5494},{22.20,1.6094},
                                     {22.20,5.8800},{21.0693,5.8800}};
        auto integer=[&](int i){binary.write(reinterpret_cast<const char*>(&i),4);};
        integer(arcs*profile);integer(2*arcs*profile);
        for(int j=0;j<arcs;++j){
            const double a=j*(2.*M_PI/arcs);
            for(const auto& v:rs){
                const double xyz[3]={-v[0]*std::cos(a),v[0]*std::sin(a),-v[1]-article::half};
                binary.write(reinterpret_cast<const char*>(xyz),24);
            }
        }
        for(int j=0;j<arcs;++j)for(int i=0;i<profile;++i){
            int u=j*profile+i,v=((j+1)%arcs)*profile+i;
            int w=((j+1)%arcs)*profile+(i+1)%profile,r=j*profile+(i+1)%profile;
            integer(u);integer(v);integer(w);integer(u);integer(w);integer(r);
        }
        inlet.B.read(binary);inlet_ready=true;
    }
    void front_rim(const threaded::Xform& pose){
        inlet_first=inlet_after=d->ncon;inlet_clear=1.e6;
        // Conservative projection bounds. The radial support includes
        // the inward sag of the tessellated bore between samples.
        const auto centre=pose.unmap({});
        const double c=-pose.z.z,l=std::hypot(pose.z.x,pose.z.y);
        const double lateral=std::hypot(centre.x,centre.y);
        const double low=1.5494+article::half,high=5.88+article::half;
        const double radial=21.0693*std::cos(M_PI/720.)*std::abs(c)-high*l-lateral;
        const double outer=lateral-22.2-high*l;
        const double distal=centre.z+std::min(low*c,high*c)-22.2*l;
        const double proximal=centre.z+std::max(low*c,high*c)+22.2*l;
        if(radial>20.5359+inlet.skin || outer>20.5359+inlet.skin ||
           distal>-.254+inlet.skin || proximal< -9.116-inlet.skin)return;
        if(!inlet_ready)build_inlet();
        inlet.scan(pose);
        if(inlet.cross.orphan||inlet.cross.active!=inlet.cross.projected||
           inlet.cross.active!=inlet.cross.covered)
            throw std::runtime_error("unresolved smooth inlet pair");
        if(inlet.min_d< -inlet.penetration)throw std::runtime_error("inlet outside local contact law");
        inlet_clear=inlet.min_d;
        const auto nut=tf(ring);
        for(const auto& c0:inlet.contacts)if(c0.d<inlet.skin){
            if(std::abs(c0.n.norm2()-1.)>1.e-7 || !std::isfinite(c0.d))throw std::runtime_error("inlet normal");
            // An artificial rear closure is interior to the continuous
            // shell. It must never be taken as a face bearing actual load.
            if(-c0.p.z-article::half>5.88-.0001 && c0.n.z>.40 && c0.d<0.)
                throw std::runtime_error("rim rear boundary outside domain");
            const int j=d->ncon;
            add(OTHER,ring_id,to3(nut.map(c0.p)),to3(nut.rot(c0.n)),c0.d,mu,inlet.skin,thread_time_s);
            screw_arm[j]=0.;
        }
        inlet_after=d->ncon;
    }
    void log_inlet()const{
        if(inlet_after==inlet_first)return;
        const char* file=std::getenv("J599_INLET_TRACE");
        if(!file||!*file)return;
        double normal=0.,moment=0.,worst=0.,back=0.;
        for(int i=inlet_first;i<inlet_after;++i){
            const auto&z=d->contact[i];const int j=z.efc_address;
            if(j<0)throw std::runtime_error("unresolved front row");
            normal+=.001*d->efc_force[j];
            worst=std::min(worst,z.dist);
            for(int a=0;a<z.dim;a++)moment+=d->efc_force[j+a]*d->efc_J[(j+a)*m->nv+m->nv-1]*1.e-6;
            if(d->efc_force[j]>0.){
                auto r=ring.inverse().apply(v3(z.pos));back=std::max(back,-r[2]-article::half);
            }
        }
        auto* fp=std::fopen(file,"ab");
        if(!fp)throw std::runtime_error("inlet audit open");
        const double record[6]={d->time,double(inlet_after-inlet_first),worst,normal,moment,back};
        auto count=std::fwrite(record,8,6,fp);std::fclose(fp);
        if(count!=6)throw std::runtime_error("inlet audit write");
    }
    void contact(){
        auto A=tf(ring.inverse()*sock);
        mesh.scan(A);
        front_rim(A);
        nthread=nsheet=0;normal_error=0.;
        const auto nut_frame=tf(ring);
        for(const auto& c:mesh.contacts)if(c.d<mesh.skin){
           ++nthread;nsheet+=c.h.kind==3;
           const double unit=std::abs(c.n.norm2()-1.);
           if(unit>=1.e-8||!std::isfinite(unit)||!std::isfinite(c.d)||!std::isfinite(c.p.norm2()))
               throw std::runtime_error("thread normal or location invalid");
           normal_error=std::max(normal_error,unit);
           add(THREAD,ring_id,to3(nut_frame.map(c.p)),to3(nut_frame.rot(c.n)),c.d,mu,mesh.skin,thread_time_s);
           screw_arm[d->ncon-1]=mesh.pitch(c);
        }
        if(mesh.cross.orphan||mesh.cross.active!=mesh.cross.projected||mesh.cross.active!=mesh.cross.covered ||
           (mesh.cross.active && (!nthread || mesh.min_d>0.)))
            throw std::runtime_error("unresolved triangle crossing");
        if(mesh.min_d < -mesh.penetration && !mesh.confirmed){
            std::fprintf(stderr,"M2 pre-step t=%.15g min_d_mm=%.16g bound_mm=%.16g depth=%.16g play=%.16g spin=%.16g active=%d covered=%d filled=%d\n",
                d->time,mesh.min_d,mesh.penetration,-(socket_inv*body).p[2],d->qpos[28],d->qpos[29],
                mesh.cross.active,mesh.cross.covered,mesh.cross.filled);
            throw std::runtime_error("unresolved thread penetration");
        }
        // 32 equal stations on the /26 metal shoulder, facing the /20 metal rim.
        const auto rel=socket_inv*body;
        if(rel.p[2]<-13.8 && !outside_both(rel)){
          for(int i=0;i<32;i++){
            double a=i*M_PI/16.;
            auto p=rel.apply({19.335*std::cos(a),19.335*std::sin(a),article::shoulder});
            auto g=p[2];
            p[2]-=.5*g;
            add(STOP,plug_id,sock.apply(p),map3(sock.r,{0.,0.,1.}),g,.26,mesh.skin,.0006);
          }
        }
    }
    void step(double supported=1.) {
        servo.read(d->qpos);
        gravity(servo,d,supported);
        mj_kinematics(m,d);
        body=Pose::body(d,sys.tool);ring=Pose::body(d,sys.ring);hand=Pose::body(d,sys.wrist);
        wire.apply(m,d,sys,body);
        if(filter.active)filter.update();
        const double before=d->time;
        kit::drive(m,d);guide_search.step1(m,d,filter);
        const bool compact=fixture::merge(m,d);
        first=d->ncon;
        inside.add(m,d);
        for(int i=inside.start;i<inside.thrust;i++)kind[i]=int(PAWL);
        for(int i=inside.thrust;i<inside.end;i++)kind[i]=int(inside.cam(i)?PAWL:THRUST);
        contact();
        detail(socket_inv*body);
        solve(compact);
        wire.observe(m,d,sys);
        if(std::abs(d->time-before-sys.dt)>1.e-8)throw std::runtime_error("physics restart");
        for(int j=0;j<mjNWARNING;j++)if(d->warning[j].number)throw std::runtime_error("physics warning");
        readout();
        if(const char* meter_path=std::getenv("J35_LOG"))audit_metal(meter_path);
        if(const char* v=std::getenv("J35_LOG")){
            if(interface.outside_leaf || interface.outside_shield || interface.wrong_hole){
                if(!range_log.is_open()){
                    range_log.open(std::string(v)+"/range.csv");
                    if(!range_log)throw std::runtime_error("measurement report unavailable");
                    range_log<<"t,leaf_outside,shield_outside,pairing_mismatch\n";
                }
                range_log<<d->time<<","<<interface.outside_leaf<<","<<interface.outside_shield<<","<<interface.wrong_hole<<"\n";
                interface.outside_leaf=interface.outside_shield=interface.wrong_hole=0;
            }
        }
        j35meter::sample(m,d,sys.tip.data(),sys.tool,sys.ring,sys.shell,2);
        if(m2log.is_open()){
            // All contacts are at the pre-integration pose, as in B4's ledger.
            double damping=0.;
            for(int k=inside.end;k<elastic_start;k++){
                if(kind[k]!=THREAD)continue;
                int j=d->contact[k].efc_address;
                if(j>=0){damping=d->efc_KBIP[4*j+1];break;}
            }
            const auto& c=mesh.cross;
            const double v[]={double(c.active),double(c.projected),double(c.covered),double(c.filled),
                double(nthread),double(nsheet),c.depth,normal_error,damping,row[THREAD].normal,
                row[STOP].normal,row[ITEM].normal,row[NUT].normal,double(loaded),row[SEAL].normal,
                double(d->ncon),-(socket_inv*body).p[2],mesh.min_d};
            m2log.write(reinterpret_cast<const char*>(v),sizeof(v));
        }
    }
    // Optional diagnostics, after integration and solver readout. No observation
    // here is shared with the plant, the drive command, or the trial evaluator.
    std::ofstream metal_log,patch_log;
    std::vector<double> audit_velocity;
    void audit_metal(const char* directory){
        if(!metal_log.is_open()){
            metal_log.exceptions(std::ios::badbit|std::ios::failbit);
            metal_log.open(std::string(directory)+"/pressure.f64",std::ios::binary);
        }
        for(int j=0;j<mesh.reports;j++){
            if(!patch_log.is_open()){
                patch_log.exceptions(std::ios::badbit|std::ios::failbit);
                patch_log.open(std::string(directory)+"/separation.f64",std::ios::binary);
            }
            const auto& p=mesh.frame;const auto& v=mesh.events[j];const auto& c=v.force;
            const double row[]={d->time,double(v.a),double(v.b),double(v.branches),double(v.planes),
               double(v.triangles),double(v.removed),v.error,v.twist,v.chord,v.zspan,
               mesh.original_min,mesh.min_d,c.d<0.?-c.d:0.,c.n.x,c.n.y,c.n.z,c.p.x,c.p.y,c.p.z,
               p.x.x,p.x.y,p.x.z,p.y.x,p.y.y,p.y.z,p.z.x,p.z.y,p.z.z,p.p.x,p.p.y,p.p.z,v.pitch};
            patch_log.write(reinterpret_cast<const char*>(row),sizeof(row));
        }
        double rec[12]{d->time,0.,0.,0.,0.,0.,0.,0.,0.,0.,0.,0.};
        const double dt=m->opt.timestep;
        if(inside.end<elastic_start){
            audit_velocity.resize(d->nefc);
            mj_mulJacVec(m,d,audit_velocity.data(),d->qvel);
            rec[7]=last_iterations;rec[8]=last_miss_N;
            for(int i=inside.end;i<elastic_start;i++){
                const auto& z=d->contact[i];auto j=z.efc_address;
                if(j<0||(kind[i]!=THREAD&&kind[i]!=STOP&&kind[i]!=OTHER))throw std::runtime_error("unaccounted metal contact");
                const auto* vel=audit_velocity.data()+j;
                const auto* lambda=d->efc_force+j;
                const bool flank=kind[i]==THREAD||kind[i]==OTHER;
                const double K=flank?8.e7:1.5e8;
                const double C=.70*std::sqrt(K*m->body_mass[m->geom_bodyid[flank?ring_id:plug_id]]);
                const double g=z.dist+vel[0]*dt;
                const double fn=lambda[0]*.001;
                const double ideal=max(0.,-K*g-C*(vel[0]+max(0.,z.dist)/dt))*.001/(flank?double(threaded::nqring):32.);
                rec[1]+=fn;rec[2]+=std::abs(fn-ideal);
                if(g>0.&&fn>1.e-8){rec[3]+=fn;rec[4]=max(rec[4],g);}
                if(z.dim==3){
                    const double excess=std::hypot(lambda[1],lambda[2])*.001-z.friction[0]*fn;
                    rec[5]=max(rec[5],excess);
                    const double w=(lambda[1]*vel[1]+lambda[2]*vel[2])*dt*1.e-6;
                    rec[6]+=w;rec[9]+=max(0.,w);
                }
                rec[10]=min(rec[10],fn);
                rec[11]+=z.dist>0.?fn:0.;
            }
        }
        metal_log.write(reinterpret_cast<const char*>(rec),sizeof(rec));
    }
    void readout(){
        row=Readout{};
        std::array<uint64_t,2> ids{};
        pawl_error=0.;
        for(int k=0;k<d->ncon;k++){
            auto& c=d->contact[k];
            double w[6]{};mj_contactForce(m,d,k,w);
            int a=c.geom[0],b=c.geom[1];
            if(a<0||b<0)throw std::runtime_error("unexpected contact type");
            int x=m->geom_bodyid[a],y=m->geom_bodyid[b];
            int f=max(sys.tip.at(a),sys.tip.at(b));
            auto type=OTHER;
            double s=(y==sys.tool||y==sys.ring)?.001:-.001;
            if(k>=first)type=Group(kind[k]);
            else if(f>=0 && (x==sys.shell || y==sys.shell)){
              type=OTHER; // a finger on the fixed flange is not holding the nut
              s=y==sys.shell?.001:-.001;
            }else if(f>=0){
              bool nut=x==sys.ring||y==sys.ring;
              type=nut?NUT:ITEM;
              (nut?row.ring:row.body)[f]+=.001*w[0];
            }else if(x==sys.shell||y==sys.shell)type=GUIDE;
            else row.unknown++;
            if(type==CLIP&&w[0]>0.){
               ids[0]|=pins[k][0];ids[1]|=pins[k][1];
            }
            if(type==PAWL&&c.efc_address>=0){
                double want=inside.predicted(m,d,k);
                pawl_error=std::max(pawl_error,.001*std::abs(w[0]-want));
            }
            V3 r=socket_inv.apply(v3(c.pos));
            R3 t;std::copy_n(c.frame,9,t.data());
            V3 force=scale(s,map3(socket_inv.r,map3(transpose(t),v3(w))));
            row.group[type].add(r,force,.001*w[0],c.dist);
            if(type==THREAD && screw_arm[k]!=0.){
                auto z=map3(socket_inv.r,v3(c.frame));
                row.group[type].moment=plus(row.group[type].moment,scale(s*w[0]*screw_arm[k],z));
            }
        }
        // Rear work is entirely in the observed contact rows. No extra torque.
        loaded=__builtin_popcountll(ids[0])+__builtin_popcountll(ids[1]);
    }
};
}
