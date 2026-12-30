"""Alternative contact reduction for a multi-turn mesh. Preserve the triangle
monitor and every sector/axial interval. Reuse local supporting vertex-face or
edge-edge witnesses in preference to an arbitrary bisector at a clipping edge.
"""
from pathlib import Path
def install(src,dst,incident=False):
    def patch(s,x,y):
        if s.count(x)!=1:raise ValueError(x)
        return s.replace(x,y)
    a=(src/'surface.hpp').read_text();b=(src/'crossing.hpp').read_text()
    a=patch(a,'  #include "crossing.hpp"', '''  std::array<std::vector<Point>,12> local_support;
  #include "crossing.hpp"''')
    a=patch(a,'    tested+=current.size();','''    for(auto& v:local_support)v.clear();
    tested+=current.size();''')
    a=patch(a,'      auto& p=contacts[12*side+min(11,idx)];','''      // Keep candidates passing both support cones before selecting a
      // single closest feature for each angular sector and normal side.
      if(u.d<=0.)local_support[min(11,idx)].push_back(u);
      auto& p=contacts[12*side+min(11,idx)];''')
    b=patch(b,'       contacts.push_back(u.q); ++cross.filled;', '''       const Point*chosen=nullptr;
       const int sector=slot(u.q)%12;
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
       contacts.push_back(chosen?*chosen:u.q); ++cross.filled;''')
    if incident:
        key='       contacts.push_back(chosen?*chosen:u.q); ++cross.filled;'
        extra=Path(__file__).resolve().parents[1]/'模型/跨界牙侧.hpp'
        b=patch(b,key,extra.read_text()+key)
    (dst/'surface.hpp').write_text(a);(dst/'crossing.hpp').write_text(b)
