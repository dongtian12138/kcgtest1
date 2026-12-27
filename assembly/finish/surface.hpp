// Contact search on the represented nonconvex, triangular screw surfaces.
// All dimensions in mm. A is the fixed socket; B is the captive, moving ring.
// Calculations are in B. Relative transforms are recomputed every physics step.
// There is no command, target lead, or axial displacement constraint in this file.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <stdexcept>
#include <vector>
#include <unordered_map>
#include <cstdint>
#include <chrono>
namespace threaded {
using std::max; using std::min;
struct V {
  double x=0.,y=0.,z=0.;
  double operator[](int i)const{return i==0?x:i==1?y:z;}
  V operator+(V v)const{return {x+v.x,y+v.y,z+v.z};}
  V operator-(V v)const{return {x-v.x,y-v.y,z-v.z};}
  V operator*(double d)const{return {d*x,d*y,d*z};}
  V operator-()const{return {-x,-y,-z};}
  double dot(V v)const{return x*v.x+y*v.y+z*v.z;}
  V cross(V v)const{return {y*v.z-z*v.y,z*v.x-x*v.z,x*v.y-y*v.x};}
  double norm2()const{return dot(*this);}
  V unit()const{return (*this)*(1./std::sqrt(max(norm2(),1.e-30)));}
};
struct Xform {
  V x{1,0,0},y{0,1,0},z{0,0,1},p;
  V rot(V v)const{return x*v.x+y*v.y+z*v.z;}
  V map(V a)const{return rot(a)+p;}
  V back(V b)const{return {b.dot(x),b.dot(y),b.dot(z)};}
  V unmap(V b)const{return back(b-p);}
  double bound(const Xform& old,double r)const{
    return std::sqrt((p-old.p).norm2())+r*std::sqrt(.5*((x-old.x).norm2()+(y-old.y).norm2()+(z-old.z).norm2()));
  }
};
struct Box {
  V lo{1e6,1e6,1e6},hi{-1e6,-1e6,-1e6};
  void add(V v){
    lo={min(lo.x,v.x),min(lo.y,v.y),min(lo.z,v.z)};
    hi={max(hi.x,v.x),max(hi.y,v.y),max(hi.z,v.z)};
  }
  void add(const Box& b){add(b.lo);add(b.hi);}
  bool overlaps(const Box& b,double m)const{
    return lo.x<=b.hi.x+m && b.lo.x<=hi.x+m && lo.y<=b.hi.y+m &&
            b.lo.y<=hi.y+m && lo.z<=b.hi.z+m && b.lo.z<=hi.z+m;
  }
};
struct Face {
  int i[3];V n;Box box;int crease[3]={-1,-1,-1};
};
struct Edge {
  int a,b;
  V normal,side[2];
  bool ok=true,paired=false;
  V face[2]{};
};
struct Node {
  Box b;int first=0,n=0,l=-1,r=-1;
};
struct Mesh {
  std::vector<V> p;
  std::vector<Face> f;
  std::vector<Edge> e;
  std::vector<std::vector<V>> neighbours;
  std::vector<int> owner;
  std::vector<std::vector<int>> incident;
  double radius=0.;
  void read(std::istream& file){
    int n,m;
    file.read((char*)&n,4);file.read((char*)&m,4);
    if(!file || n<3||m<1||n>1000000||m>1000000)throw std::runtime_error("thread asset size");
    owner.assign(n,-1);p.resize(n);f.resize(m);neighbours.resize(n);
    static_assert(sizeof(V)==24);
    file.read((char*)p.data(),24*n);
    for(auto v:p)radius=max(radius,std::sqrt(v.norm2()));
    std::unordered_map<uint64_t,int> by;
    for(int j=0;j<m;j++){
      auto& q=f[j];file.read((char*)q.i,12);
      if(!file)throw std::runtime_error("thread asset missing");
      for(int i:q.i){if(i<0||i>=n)throw std::runtime_error("thread index");owner[i]=j;q.box.add(p[i]);}
      q.n=(p[q.i[1]]-p[q.i[0]]).cross(p[q.i[2]]-p[q.i[0]]).unit();
      for(int k=0;k<3;k++){
        int a=q.i[k],b=q.i[(k+1)%3],c=q.i[(k+2)%3];
        auto side=p[c]-p[a],along=(p[b]-p[a]).unit();
        side=(side-along*along.dot(side)).unit();
        auto key=(uint64_t(min(a,b))<<32)|uint32_t(max(a,b));
        auto it=by.emplace(key,int(e.size()));
        if(it.second){
          neighbours[a].push_back(along);neighbours[b].push_back(-along);
          e.push_back(Edge{a,b,q.n,{side,side}});
        }else{
          auto& item=e[it.first->second];
          item.side[1]=side;
          item.paired=true;item.face[0]=item.normal;item.face[1]=q.n;
          // Store the shared crease only on its second face to avoid
          // duplicates. Never infer another face across a cut boundary.
          if(item.normal.dot(side)>1.e-10)q.crease[k]=it.first->second;
          item.ok=item.normal.dot(side)<-1.e-9 && item.normal.dot(q.n)<1.-1.e-14;
          item.normal=(item.normal+q.n).unit();
        }
      }
    }
    incident.resize(n);
    for(int i=0;i<int(e.size());i++){
      const auto& q=e[i];
      if(q.ok && q.paired){incident[q.a].push_back(i);incident[q.b].push_back(i);}
    }
  }
  bool support(int id,V n,double slack)const{
    for(auto d:neighbours[id])if(n.dot(d)>slack)return false;
    return true;
  }
};
struct Near {
  // Socket witness, nut witness. For point to triangle, one of these is a vertex index.
  int a,b,kind;
  bool operator<(Near q)const{return kind!=q.kind?kind<q.kind:a!=q.a?a<q.a:b<q.b;}
};
struct Point {
  double d=1e9;V p,n; Near h{};
};
inline bool inside(const Mesh& m,const Face& t,V x,double w){
  for(int k=0;k<3;k++){
    V a=m.p[t.i[k]],b=m.p[t.i[(k+1)%3]],u=b-a;
    double r=(t.n.cross(u)).dot(x-a);
    if(r<0. && r*r>w*w*u.norm2())return false;
  }
  return true;
}
struct Scene {
  Mesh A,B;
  std::vector<Near> list;
  double min_d=1e9,scan_time=0.,pair_time=0.,radius=.16,skin=.002;
  long builds=0,samples=0,examined=0,tested=0,hits=0,maximum=0;
  bool timed=false;
  Xform frame,center;
  void init(const char* name){
    std::ifstream f(name,std::ios::binary);A.read(f);B.read(f);
    if(f.peek()!=EOF)throw std::runtime_error("thread asset tail");
    list.reserve(1024);
  }
  // A hierarchy of swept feature lists. All coordinates are in the ring frame.
  // For each cache the translation plus the rigid rotation chord at A.radius
  // bounds the motion of ANY point of A. It also bounds how far each vertex
  // of B moves in the coordinates of A for relevant local witnesses.
  // Use an explicit angular allowance for support cones on both surfaces.
  // Only a narrow phase evaluation is allowed to generate contact forces.
  // Bounds for complete feature enumeration only. Neither value changes
  // the contact onset, gap, elastic law, or physical success criterion.
  static constexpr double legacy_depth=.020;
  static constexpr double lookup_depth=.080;
  struct Lane {
    std::vector<Near> ids;
    Xform at;
    long updates=0;
  };
  Lane middle,shortlist,sleeping;
  // Point versus the inward crease between two faces. Behind a concave
  // ridge the foot of a point can be just outside BOTH triangles. Require
  // a projection on the shared finite edge, outside both face interiors,
  // behind both oriented half-planes and supported by the opposing vertex.
  bool fold(Near h,double travel,Point* hit)const{
    bool from_a=h.kind==5;
    auto& target=from_a?B:A;
    auto& e=target.e[from_a?h.b:h.a];
    const V x=from_a?frame.map(A.p[h.a]):frame.unmap(B.p[h.b]);
    const V a=target.p[e.a],v=target.p[e.b]-a;
    const double l=v.norm2(),s=v.dot(x-a);
    const double dr=hit?0.:travel*(1.+lookup_depth/A.radius)+1.e-8;
    if(!(s>=0. && s<=l)){
        if(hit)return false;
        double excess=s<0.?-s:s-l;
        if(excess*excess>dr*dr*l)return false;
    }
    const V p=a+v*(s/l),w=x-p;
    const double reach=lookup_depth+dr;
    const double g=w.norm2();
    if(g>reach*reach)return false;
    if(e.face[0].dot(w)>dr||e.face[1].dot(w)>dr||
       e.side[0].dot(w)>dr ||e.side[1].dot(w)>dr)return false;
    const V relative=from_a?frame.back(w):frame.rot(w);
    auto& source=from_a?A:B;
    const int index=from_a?h.a:h.b;
    if(!hit)return source.support(index,relative,dr+travel*lookup_depth/A.radius+1.e-8);
    if(g<1.e-24)return false;
    const double depth=std::sqrt(g);
    if(!source.support(index,relative*(1./depth),5.e-8))return false;
    const V mid=p+w*.5;
    if(from_a)*hit={-depth,mid,w*(1./depth),h};
    else *hit={-depth,frame.map(mid),relative*(-1./depth),h};
    return true;
  }
  bool possible(Near h,double travel) const {
    if(h.kind>=5)return fold(h,travel,nullptr);
    const double reach=travel+std::max(skin,lookup_depth);
    const double turn=travel/A.radius;
    auto point=[&](const Mesh& m,int j,V p){
      auto& t=m.f[j];double g=t.n.dot(p-m.p[t.i[0]]);
      return g<=skin+travel && g>=-lookup_depth-travel && inside(m,t,p,travel+1.e-8);
    };
    if(h.kind==0){
      if(!point(B,h.b,frame.map(A.p[h.a])))return false;
      return A.support(h.a,-frame.back(B.f[h.b].n),turn+1.e-7);
    }
    if(h.kind==1){
      // Inverting the motion can move a B vertex through the same chord,
      // plus the small rotation of the witness gap. A valid contact is at
      // most max(skin,lookup_depth) away from a point of A.
      auto& f=A.f[h.a];
      auto x=frame.unmap(B.p[h.b]);
      double g=f.n.dot(x-A.p[f.i[0]]);
      const double dr=travel+turn*std::max(skin,lookup_depth)+1.e-8;
      if(g>skin+dr||g< -reach||!inside(A,f,x,dr))return false;
      return B.support(h.b,-frame.rot(f.n),turn+1.e-7);
    }
    auto& a=A.e[h.a];auto& b=B.e[h.b];
    V p=frame.map(A.p[a.a]),q=B.p[b.a],u=frame.rot(A.p[a.b]-A.p[a.a]),v=B.p[b.b]-q;
    V axis=u.cross(v);
    double l=axis.norm2(),ab=u.norm2()*v.norm2();
    if(l<1.e-18*ab)return true;
    V d=q-p;
    double z=axis.dot(d);
    if(z*z>reach*reach*l)return false;
    // The displacement of a material point on A is bounded by travel.
    // Its future separation from B is normal to the fixed edge and to the
    // rotated moving edge. The projection of that normal onto today's edge
    // plane is bounded by min(1, turn/sin(angle)). Use this only to cull.
    const double axis_len=std::sqrt(l),swing=turn*std::sqrt(ab);
    // A ridge junction can stop at an endpoint without either
    // infinite-line projection being on its finite edge. Its Euclidean
    // neighbourhood gives a conservative projected allowance.
    const double pad=(reach+1.e-8)*axis_len;
    auto outside=[&](double t,double edge){
       auto delta=t<0.?t:(t>l?t-l:0.);
       return delta*delta>pad*pad*edge;
    };
    if(outside(d.cross(v).dot(axis),v.norm2())||outside(d.cross(u).dot(axis),u.norm2()))return false;
    // This also handles a change of the sign of the cross product.
    V back=frame.back(axis);
    double slack=swing+1.e-7*(axis_len+swing);
    auto allow=[&](const Edge& e,V n){
       return e.normal.dot(n)>=-slack && e.side[0].dot(n)<=slack && e.side[1].dot(n)<=slack;
    };
    // When the cross product can reverse, keep both orientations.
    double high=(swing>=axis_len ? reach : travel+skin+1.e-8)*axis_len;
    return (z<=high&&allow(a,back)&&allow(b,-axis))||(-z<=high&&allow(a,-back)&&allow(b,axis));
  }
  void select(Lane& dest,const std::vector<Near>& items,double travel) {
    dest.at=frame;dest.updates++;dest.ids.clear();
    for(auto h:items)if(possible(h,travel))dest.ids.push_back(h);
  }
  // Each primitive is indexed once, even when its incident triangles are
  // spread across different parts of the hierarchy. The stationary tree is
  // built once in ring coordinates. A moved socket is just a set of queries.
  struct Index {
    struct Feature { Box b; int i; };
    std::vector<Feature> f;
    std::vector<Node> nodes;
    int build(int i,int count) {
      const int root=nodes.size();
      nodes.emplace_back();Node n{{},i,count};
      for(int k=i;k<i+count;k++)n.b.add(f[k].b);
      if(count>10) {
        V v=n.b.hi-n.b.lo;
        int a=v.x>v.y?(v.x>v.z?0:2):(v.y>v.z?1:2);
        int split=count/2;
        auto s=f.begin()+i;
        std::nth_element(s,s+split,s+count,[a](const Feature& x,const Feature& y){
            double cx=x.b.lo[a]+x.b.hi[a],cy=y.b.lo[a]+y.b.hi[a];
            return cx<cy||(cx==cy&&x.i<y.i);});
        n.l=build(i,split);n.r=build(i+split,count-split);
      }
      nodes[root]=n;return root;
    }
    template<typename F>
    void query(const Box& box,int i,const F& op) const {
      const auto& n=nodes[i];
      if(!n.b.overlaps(box,0.))return;
      if(n.l>=0){query(box,n.l,op);query(box,n.r,op);return;}
      for(int j=n.first;j<n.first+n.n;j++)
         if(f[j].b.overlaps(box,0.))op(f[j].i);
    }
  };
  Index faces,edges,vertices;
  std::vector<V> mapped;
  void index() {
    for(int i=0;i<int(B.f.size());i++)faces.f.push_back({B.f[i].box,i});
    for(int i=0;i<int(B.e.size());i++)if(B.e[i].ok){
      Box b;b.add(B.p[B.e[i].a]);b.add(B.p[B.e[i].b]);
      edges.f.push_back({b,i});
    }
    for(int i=0;i<int(B.p.size());i++)if(B.owner[i]>=0)
      vertices.f.push_back({{B.p[i],B.p[i]},i});
    for(auto* h:{&faces,&edges,&vertices}) h->build(0,h->f.size());
  }
  void build(){
    center=frame;builds++;list.clear();
    const double t=radius+1.e-8,w=t+max(skin,lookup_depth);
    const V d{w,w,w};
    auto consider=[&](Near h){examined++;if(possible(h,t))list.push_back(h);};
    if(mapped.empty()){mapped.resize(A.p.size());index();}
    for(int i=0;i<int(A.p.size());i++){
      const auto p=mapped[i]=frame.map(A.p[i]);
      if(A.owner[i]>=0)
        faces.query({p-d,p+d},0,[&](int j){
          consider({i,j,0});
          for(int e:B.f[j].crease)if(e>=0)consider({i,e,5});
        });
    }
    for(int i=0;i<int(A.f.size());i++) {
      Box q;for(int k:A.f[i].i)q.add(mapped[k]);
      vertices.query({q.lo-d,q.hi+d},0,[&](int j){
         consider({i,j,1});
         for(int e:A.f[i].crease)if(e>=0)consider({e,j,6});
      });
    }
    for(int i=0;i<int(A.e.size());i++) {
      auto& e=A.e[i];if(!e.ok)continue;
      Box q;q.add(mapped[e.a]);q.add(mapped[e.b]);
      edges.query({q.lo-d,q.hi+d},0,[&](int j){consider({i,j,2});});
    }
    maximum=max(maximum,(long)list.size());
  }
  static bool side(const Edge&e,V n){
    return e.normal.dot(n)>=0. && e.side[0].dot(n)<=5e-8 && e.side[1].dot(n)<=5e-8;
  }
  // Contact of a ridge with a junction of two other ridges. The
  // infinite-line feet can fall just beyond BOTH incident segments.
  // The projected joint is then a local minimum of the separation
  // from the other segment, even if not a support vertex of its mesh.
  // Work in the frame of the single edge. Test only the penetrating
  // case: never attract isolated endpoints separated in free space.
  Point junction(Near h,bool fixed_a,int j)const{
    const Mesh& m=fixed_a?A:B;
    const Mesh& o=fixed_a?B:A;
    const auto& a=m.e[fixed_a?h.a:h.b];
    if(!a.paired||o.incident[j].size()<2)return {};
    const V p=m.p[a.a],u=m.p[a.b]-p;
    const V q=fixed_a?frame.unmap(o.p[j]):frame.map(o.p[j]);
    const double l=u.norm2(),r=(q-p).dot(u);
    if(r<=0.||r>=l)return {};
    const V foot=p+u*(r/l),w=foot-q;
    const double d2=w.norm2();
    if(d2<1.e-24||d2>lookup_depth*lookup_depth)return {};
    const double depth=std::sqrt(d2);
    const V n=w*(1./depth);
    // The joint must lie behind both incident faces of the single
    // convex ridge. Its normal must lie inside the normal wedge.
    if(!side(a,n)||a.face[0].dot(n)<=0.||a.face[1].dot(n)<=0.)return {};
    // Both opposing ridges must be convex and admit their common
    // line normals in the original normal cones. Their continuations
    // must bracket the joint on opposite sides in the projection.
    int found=0;
    for(int i:o.incident[j]){
      const auto& b=o.e[i];if(!b.paired)continue;
      const auto z=o.p[b.a==j?b.b:b.a]-o.p[j];
      const V v=fixed_a?frame.back(z):frame.rot(z);
      if(w.dot(v)>=0.)continue; // closest point would lie on the segment
      V h0=u.cross(v);
      const double s=h0.dot(n);
      if(h0.norm2()<1.e-18*l*v.norm2()||s==0.)continue;
      const V f=(s>0.?h0:-h0).unit();
      const V k=fixed_a?frame.rot(-f):frame.back(-f);
      if(!side(a,f)||!side(b,k))continue;
      found|=s>0.?1:2;
    }
    if(found!=3)return {};
    V mid=q+w*.5;
    if(fixed_a)return {-depth,frame.map(mid),frame.rot(n),{h.a,j,3}};
    return {-depth,mid,-n,{j,h.b,4}};
  }
  Point test(Near h)const{
    if(h.kind>=5){ Point v;fold(h,0.,&v);return v; }
    if(h.kind==0){
      auto v=frame.map(A.p[h.a]);auto& t=B.f[h.b];
      auto n=t.n;double gap=n.dot(v-B.p[t.i[0]]);
      if(gap>skin || !inside(B,t,v,1.e-9) || !A.support(h.a,-frame.back(n),5.e-8))return {};
      return {gap,v-n*(gap*.5),-n,h};
    }
    if(h.kind==1){
      auto v=B.p[h.b];auto& t=A.f[h.a];
      V p=frame.unmap(v),u=t.n;
      double gap=u.dot(p-A.p[t.i[0]]);
      if(gap>skin || !inside(A,t,p,1.e-9) || !B.support(h.b,-frame.rot(u),5.e-8))return {};
      auto n=frame.rot(u);
      return {gap,v-n*(gap*.5),n,h};
    }
    auto& a=A.e[h.a];auto& b=B.e[h.b];
    V p=frame.map(A.p[a.a]),q=B.p[b.a],u=frame.rot(A.p[a.b]-A.p[a.a]),v=B.p[b.b]-q;
    V n=u.cross(v),d=q-p;
    double l=n.norm2();if(l<1.e-18*u.norm2()*v.norm2())return {};
    double r=(d.cross(v)).dot(n);
    double s=(d.cross(u)).dot(n);
    if(r<0.||r>l||s<0.||s>l){
      Point vtx;
      if(s<0.||s>l)vtx=junction(h,true,s<0.?b.a:b.b);
      if(r<0.||r>l){
         Point u0=junction(h,false,r<0.?a.a:a.b);
         if(u0.d<vtx.d)vtx=u0;
      }
      return vtx;
    }
    n=n*(1./std::sqrt(l));
    if(n.dot(b.normal)>0.)n=-n;
    if(!side(b,-n)||!side(a,frame.back(n)))return {};
    double gap=n.dot(d);if(gap>skin)return {};
    return {gap,p+u*(r/l)+n*(.5*gap),n,h};
  }
  // Retain spatially separated patches with distinct normal directions.
  std::array<Point,36> contacts;
  void scan(const Xform& pose){
    auto begin=std::chrono::steady_clock::now();
    auto motion=frame.bound(pose,A.radius);
    samples++; frame=pose;
    for(auto& p:contacts)p.d=1e9;
    min_d=1e9;
    // In A coordinates the ring front is z<=-1.5494 locally and the first
    // crest starts behind it. Skip only with a positive, conservative bound.
    V inv=frame.unmap({});
    double tilt=std::hypot(frame.x.z,frame.y.z);
    if(inv.z-1.54*frame.z.z-24.*tilt>.1 && frame.z.z<-.9)return;
    bool refresh=!builds||frame.bound(center,A.radius)>radius;
    if(refresh)build();
    refresh=refresh||frame.bound(middle.at,A.radius)>.030;
    if(refresh) select(middle,list,.030);
    if(refresh||frame.bound(shortlist.at,A.radius)>.004){
      select(shortlist,middle.ids,.004);
      sleeping.updates=0;
    }
    // During a hold, keep the very small list for as long as the measured
    // pose remains in its certified neighbourhood. Never infer static contact.
    const bool slow=motion<=.00004;
    if(slow && (!sleeping.updates||frame.bound(sleeping.at,A.radius)>.0003))
      select(sleeping,shortlist.ids,.0003);
    const auto& current=slow?sleeping.ids:shortlist.ids;
    auto mid=std::chrono::steady_clock::now();
    tested+=current.size();
    for(auto h:current){
      Point u=test(h);
      if(u.d>skin)continue;
      hits++;
      min_d=min(min_d,u.d);
      int side=u.n.z>.40?0:(u.n.z<-.40?1:2);
      int idx=int((std::atan2(u.p.y,u.p.x)+3.141592653589793)*(12./(2.*3.141592653589793)));
      auto& p=contacts[12*side+min(11,idx)];
      if(u.d<p.d || (u.d==p.d && u.h<p.h))p=u;
    }
    if(timed){
      pair_time+=std::chrono::duration<double>(mid-begin).count();
      scan_time+=std::chrono::duration<double>(std::chrono::steady_clock::now()-mid).count();
    }
  }
};
}
