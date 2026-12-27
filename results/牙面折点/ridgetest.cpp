#include "check.hpp"
#include <iostream>
#include <iomanip>
using namespace threaded;
int main(int argc,char**argv){
 if(argc!=2)return 1;
 Scene s;s.init(argv[1]);
 sheets::Audit other;other.init(argv[1]);
 std::cout<<std::setprecision(14);
 std::cout<<"id,gap,kind,a,b,nx,ny,nz,x,y,z,proper,length,ia,ib,points,bridges\n";
 Xform t;
 for(int i=0;std::cin>>t.x.x;i++){
  std::cin>>t.x.y>>t.x.z>>t.y.x>>t.y.y>>t.y.z>>t.z.x>>t.z.y>>t.z.z>>t.p.x>>t.p.y>>t.p.z;
  if(!std::cin)return 2;
  s.scan(t);
  auto e=other.scan(t);Point w;
  int n=0,c=0;
  for(auto p:s.contacts) {
    if(p.d<=s.skin){n++;if(p.h.kind>=3)c++;}
    if(p.d<w.d)w=p;
  }
  std::cout<<i<<','<<w.d<<','<<w.h.kind<<','<<w.h.a<<','<<w.h.b<<','<<w.n.x<<','<<w.n.y<<','<<w.n.z<<','<<w.p.x<<','<<w.p.y<<','<<w.p.z<<','<<e.proper<<','<<e.length<<','<<e.ia<<','<<e.ib<<','<<n<<','<<c<<'\n';
 }
}
