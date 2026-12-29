// Offline numerical checks. Do not insert this translation unit into a controller.
#include "plant.hpp"
#include <cmath>
#include <cstdio>
#include <cstring>
using namespace mating;
static Pose part(double D,double angle,double tx,double ty,double hx,double hy){
    // Map +s from the mating face towards the plug cable.
    mjtNum rot[9],q[4],v[3]={tx,ty,-angle};
    mju_axisAngle2Quat(q,v,0.);
    mjtNum a=mju_normalize3(v);
    if(a>1.e-12)mju_axisAngle2Quat(q,v,a);else mju_unit4(q);
    mju_quat2Mat(rot,q);
    Pose p{};std::copy_n(rot,9,p.r.data());p.p={hx,hy,-D};return p;
}
extern "C" int physical(int n,const double*plan,double*out,char*err){
    try{
        bearing::Profile profile;
        bearing::Pack w{};
        for(int i=0;i<n;i++,plan+=6,out+=27){
            w.reset();
            Pose p=part(plan[0],plan[1],plan[2],plan[3],plan[4],plan[5]);
            profile.contacts(p,w);
            double F[4][5]={};
            unsigned long long ids[2]={};
            w.submit([&](bearing::Source s,V3 p,V3 nor,double g,double k,double damper,std::array<uint64_t,2> mask){
                if(std::abs(mju_norm3(nor.data())-1.)>1.e-8 || g>=0||k<=0||damper<0)
                    throw std::runtime_error("bad contact");
                double f=-k*g*.001;
                for(int j=0;j<3;j++)F[s][j]+=nor[j]*f;
                F[s][3]+=f;F[s][4]+=f*std::hypot(nor[0],nor[1]);
                if(s==bearing::CLIP){ids[0]|=mask[0];ids[1]|=mask[1];}
            });
            double loss=0.,moment=0.;
            for(int s=0;s<4;s++){
                std::copy_n(F[s],5,out+5*s);
                loss+=w.stats[s].loss;moment+=w.stats[s].couple;
            }
            out[20]=w.wet;out[21]=__builtin_popcountll(ids[0])+__builtin_popcountll(ids[1]);
            out[22]=loss;out[23]=moment;out[24]=profile.outside_leaf;
            out[25]=profile.outside_shield;out[26]=profile.wrong_hole;
        }
        return 0;
    }catch(const std::exception&e){std::snprintf(err,256,"%s",e.what());return -1;}
}
extern "C" int thread(int n,const double*plan,const char*name,double*out,char*err){
    try{
        threaded::Scene mesh;mesh.init(name);
        const Pose flip{R3{-1.,0.,0.,0.,1.,0.,0.,0.,-1.},V3{}};
        for(int i=0;i<n;i++,plan+=3,out+=6){
            const Pose ring=part(plan[0]+plan[2],plan[1],0.,0.,0.,0.)*flip;
            mesh.scan(tf(ring.inverse()));
            out[0]=mesh.min_d;
            int cnt=0;
            for(auto&p:mesh.contacts)if(p.d<mesh.skin)cnt++;
            out[1]=cnt;out[2]=mesh.cross.active;out[3]=mesh.cross.covered;
            out[4]=mesh.cross.orphan;out[5]=mesh.cross.projected;
        }
        return 0;
    }catch(const std::exception&e){std::snprintf(err,256,"%s",e.what());return -1;}
}
