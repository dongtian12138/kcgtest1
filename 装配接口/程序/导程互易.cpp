// Virtual work on the actual assembly mesh, prior to integration.
// Neither controller variables nor the MuJoCo optimizer enter this test.
#include "plant.hpp"
#include <cstdio>
using namespace mating;
extern "C" int scan_lead(int n, double const* q, const char*path, double*out, char*err){
    try{
        threaded::Scene mesh;mesh.init(path);
        for(int i=0;i<n;i++,q+=4,out+=14){
            double rot[9],quat[4],axis[3]={0.,0.,-1.};
            mju_axisAngle2Quat(quat,axis,q[1]);mju_quat2Mat(rot,quat);
            Pose a{};std::copy_n(rot,9,a.r.data());a.p={0.,0.,-q[0]-article::half};
            const Pose f=a*Pose{R3{-1.,0.,0.,0.,1.,0.,0.,0.,-1.},V3{}};
            const auto world=tf(f);mesh.scan(tf(f.inverse()));
            V F{},pF{};double m=0.,pm=0.,fn=0.,bad=0.,slip=0.,scale=0.;
            int nc=0,ns=0;
            for(const auto& c:mesh.contacts)if(c.d<0.){
                ++nc;ns+=c.h.kind==3;
                const V r=world.map(c.p),normal=world.rot(c.n);
                const double load=80000./12.*(-c.d);
                const V vel=V{r.y,-r.x,-q[3]}*q[2];
                const double sp=normal.dot(vel);V t=vel-normal*sp;
                const V dry=normal*load,sliding=dry-t.unit()*(article::thread_mu*load);
                F=F+dry;pF=pF+sliding;fn+=load;
                m+=r.cross(dry).z;pm+=r.cross(sliding).z;
                slip+=std::abs(sp)*load;scale+=load*std::sqrt(vel.norm2());
                if(normal.z*q[2]>=0.)bad+=load;
            }
            out[0]=mesh.min_d;out[1]=nc;out[2]=ns;out[3]=mesh.cross.active;
            out[4]=mesh.cross.orphan;out[5]=mesh.cross.covered;
            out[6]=F.z;out[7]=m;out[8]=std::hypot(F.x,F.y);out[9]=pF.z;out[10]=pm;
            out[11]=fn;out[12]=bad;out[13]=scale>0.?slip/scale:0.;
            if(mesh.cross.active!=mesh.cross.covered||mesh.cross.active!=mesh.cross.projected)
                throw std::runtime_error("uncovered intersection");
        }
    }catch(const std::exception&e){std::snprintf(err,256,"%s",e.what());return -1;}
    return 0;
}
