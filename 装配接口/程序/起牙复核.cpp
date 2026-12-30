// Independent read-only view of closest supporting features in a fixed pose.
// Geometry output only. No evaluation policy or pressure is changed here.
#include "surface.hpp"
#include <iostream>
#include <iomanip>
using namespace threaded;
int main(int argc,char**argv){
 if(argc!=3)return 2;
 Scene mesh;mesh.init(argv[1]);
 std::ifstream file(argv[2],std::ios::binary);Xform frame;
 std::cout<<std::setprecision(17);
 while(file.read(reinterpret_cast<char*>(&frame),sizeof(frame))){
    mesh.scan(frame);
    if(mesh.cross.orphan||mesh.cross.active!=mesh.cross.covered||mesh.cross.active!=mesh.cross.projected)
        throw std::runtime_error("unresolved face");
    std::cout<<mesh.min_d<<" "<<mesh.cross.depth<<" "<<mesh.cross.active<<" "<<mesh.cross.filled;
    for(const auto&v:mesh.contacts)if(v.d<0.){
        double r=std::hypot(v.p.x,v.p.y);
        double radial=(v.p.x*v.n.x+v.p.y*v.n.y)/r,tangent=v.p.cross(v.n).z/r;
        auto a=v.p-v.n*(v.d*.5);auto b=v.p+v.n*(v.d*.5);
        std::cout<<" "<<v.h.kind<<" "<<v.d<<" "<<r<<" "<<v.p.z<<" "<<std::atan2(v.p.y,v.p.x)*180/M_PI<<" "<<radial<<" "<<tangent<<" "<<v.n.z
                 <<" "<<a.x<<" "<<a.y<<" "<<a.z<<" "<<b.x<<" "<<b.y<<" "<<b.z;
    }
    std::cout<<"\n";
 }
 return file.eof()?0:2;
}
