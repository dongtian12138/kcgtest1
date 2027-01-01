// Audit positions from the early integration. The controller never imports this unit.
// A separate mesh pass answers: did activating detailed contacts at the seam miss
// a *modelled* earlier reaction? These values do not certify a real connector.
#include "plant.hpp"
using namespace mating;
extern "C" int before(mjModel* m,mjData* d,const char* path,const double* history,
                      long n,double* result){
    try{
        Topology topo(m);
        if(m->nq!=30 || topo.ring<0 || n<1)return 2;
        threaded::Scene surfaces;surfaces.init(path);
        bearing::Profile profile;
        double worst=1e6,body_depth=-1e6,nut_depth=-1e6,time=-1.;
        long thread=0,others=0,near=0;
        for(long i=0;i<n;i++){
            const auto row=history+i*31;
            std::copy_n(row+1,30,d->qpos);
            mj_kinematics(m,d);
            const Pose socket=Pose::body(d,topo.shell);
            const Pose nut=Pose::body(d,topo.ring);
            const Pose body=socket.inverse()*Pose::body(d,topo.tool);
            const Pose T=socket.inverse()*nut;
            // Both selected triangle surfaces lie inside their respective
            // vertex spheres, irrespective of orientation.
            auto l=mju_norm3(T.p.data());
            if(l<=surfaces.A.radius+surfaces.B.radius+surfaces.skin){
                ++near;
                surfaces.scan(tf(nut.inverse()*socket));
                if(surfaces.min_d<surfaces.skin){
                    ++thread;
                    if(time<0.)time=row[0];
                    worst=std::min(worst,surfaces.min_d);
                }
            }
            if(std::hypot(body.p[0],body.p[1])<60.){
                body_depth=std::max(body_depth,-body.p[2]);
                nut_depth=std::max(nut_depth,-T.p[2]);
                if(body.p[2]<=-7.3){
                    bearing::Pack pack{};
                    profile.contacts(body,pack);
                    bool hit=false;
                    pack.submit([&](bearing::Source,V3,V3,double gap,double,double,std::array<uint64_t,2>){
                        if(gap<=0.)hit=true;
                    });
                    if(body.p[2]<-13.8){
                        for(int k=0;k<32;k++){
                            auto a=M_PI*k/16;
                            if(body.apply({19.335*std::cos(a),19.335*std::sin(a),article::shoulder})[2]<=0.)hit=true;
                        }
                    }
                    if(hit){
                        if(time<0.)time=row[0];
                        ++others;
                    }
                }
            }
        }
        result[0]=thread;result[1]=others;result[2]=near;result[3]=time;
        result[4]=body_depth;result[5]=nut_depth;result[6]=worst;
        return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return -1;}
}
