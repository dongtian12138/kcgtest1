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
