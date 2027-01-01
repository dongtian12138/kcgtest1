// The flat flange is a non-convex mesh with through-slots. Adjacent
// prisms can report exactly the same contact on a shared vertex/edge.
// Keep a single constraint for geometrically indistinguishable witnesses.
// This touches no jaw/plug, connector/connector or body support pairs.
#pragma once
#include <mujoco/mujoco.h>
#include <limits>
#include <cmath>
namespace fixture {
inline bool merge(const mjModel* m,mjData*d){
   const int count=d->ncon;
   int kept=0;
   // Float mesh coordinates are converted to doubles by the solver.
   // 16 ulp at the flange radius is 0.000061 mm, well below mesh resolution.
   constexpr double eps=16.*32.*std::numeric_limits<float>::epsilon();
   constexpr double unit=16.*std::numeric_limits<float>::epsilon();
   auto plate=[&](int id){return id>=0 && m->geom_contype[id]==0 && m->geom_conaffinity[id]==2;};
   for(int i=0;i<count;++i){
       const auto& q=d->contact[i];
       const int k=plate(q.geom[0])?0:(plate(q.geom[1])?1:-1);
       bool duplicate=false;
       if(k>=0){
          for(int j=kept-1;j>=0;--j){
              auto& w=d->contact[j];
              if(q.geom[1-k]!=w.geom[1-k] || !plate(w.geom[k]))continue;
              if(std::abs(q.dist-w.dist)>eps || mju_dist3(q.pos,w.pos)>eps || mju_dist3(q.frame,w.frame)>unit)continue;
              if(q.dist<w.dist)w=q;
              duplicate=true;break;
          }
       }
       if(!duplicate){
          if(i!=kept)d->contact[kept]=q;
          ++kept;
       }
   }
   d->ncon=kept;
   return kept!=count;
}
}
