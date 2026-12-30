// Emit the two original contact sites and all candidate directions obtained
// when a wider lookup is used. This does not integrate any physical state.
#include "surface.hpp"
#include <iostream>
#include <iomanip>
using namespace threaded;
int main(int argc,char**argv) {
  if(argc!=3)return 2;
  Scene s;s.init(argv[1]);s.penetration=std::stod(argv[2]);
  Xform t;std::cout<<std::setprecision(17);
  while(std::cin.read(reinterpret_cast<char*>(&t),sizeof(t))) {
    s.builds=0;s.coarse.ready=false;s.scan(t);
    std::cout<<s.min_d<<" "<<s.cross.active<<" "<<s.cross.filled;
    for(const auto& q:s.contacts)if(q.d<0) {
        auto a=q.p-q.n*(.5*q.d),b=q.p+q.n*(.5*q.d);
        std::cout<<" "<<q.h.kind<<" "<<q.h.a<<" "<<q.h.b<<" "<<q.d<<" "
                 <<a.x<<" "<<a.y<<" "<<a.z<<" "<<b.x<<" "<<b.y<<" "<<b.z<<" "
                 <<q.n.x<<" "<<q.n.y<<" "<<q.n.z;
    }
    std::cout<<"\n";
  }
  return std::cin.eof()?0:3;
}
