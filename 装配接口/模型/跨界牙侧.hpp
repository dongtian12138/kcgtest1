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
           for(int k:{(sector+11)%12,(sector+1)%12})for(const Point& p:local_support[k]){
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
