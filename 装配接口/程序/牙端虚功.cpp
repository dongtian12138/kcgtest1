// Check the geometric variation of the metal potential, independently of the
// computed force or normal, and count the radial contact family separately.
#include "surface.hpp"
#include <cstdio>
using namespace threaded;
extern "C" int elastic(int n,const char*blob,const double*x,double*out,char*err) {
 try {
    Scene mesh;mesh.init(blob);
    for(int i=0;i<n;i++,x+=2,out+=8){
        const double a=x[1],c=std::cos(a),s=std::sin(a);
        const Xform inv={{-c,s,0.},{s,c,0.},{0.,0.,-1.},{0.,0.,-x[0]-.5}};
        mesh.scan(inv);
        if(mesh.cross.orphan||mesh.cross.projected!=mesh.cross.active||mesh.cross.covered!=mesh.cross.active)
            throw std::runtime_error("unresolved");
        for(auto& q:mesh.contacts)if(q.d<0.){
            const double k=80000./12.;
            out[0]+=.5*k*q.d*q.d;
            ++out[1];
            if(std::abs(q.n.z)<.4){
                ++out[2];
                out[3]+=k*q.d*q.n.z;
                out[4]+=k*q.d*q.p.cross(q.n).z;
            }
        }
        out[5]=mesh.min_d;out[6]=mesh.cross.active;out[7]=mesh.cross.depth;
    }
 }catch(const std::exception&e){std::snprintf(err,256,"%s",e.what());return 1;}
 return 0;
}
