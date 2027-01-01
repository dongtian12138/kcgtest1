// K: calibrated equivalent moments from four strains and the bridge circuit.
// Filtering and digitisation live on the instrument side. Only the three
// calibrated readbacks and their acquisition number reach J's controller.
#pragma once
#include "kit_load.hpp"
#include <array>
#include <algorithm>
#include <random>
#include <cmath>
#include <stdexcept>
namespace transducer {
using Triple=std::array<double,3>;
struct RootBridge {
    Triple gain{},offset{},integral{},digital{},pending{};
    int phase=0,frame=0; double scale=1.;
    double state[3][4]{};
    std::mt19937_64 rng;
    std::normal_distribution<double> normal;
    explicit RootBridge(const mjModel* m,unsigned long seed):rng(seed^0x49d2bc7ae31846bfULL){
        scale=std::getenv("J_BRIDGE_STRESS")?2.:1.;
        std::uniform_real_distribution<double> u(-1.,1.);
        for(int k=0;k<3;k++){
            if(m->jnt_bodyid[kit::flex[k]]!=kit::carriers[k])throw std::runtime_error("K bridge topology");
            gain[k]=1.+.03*scale*u(rng);offset[k]=.06*scale*u(rng);
        }
    }
    Triple section(const mjModel*m,const mjData*d)const{
        Triple values{};
        for(int k=0;k<3;k++)values[k]=kit::sense(m,d,k).moment;
        return values;
    }
    // A ZOH input over each physics step. The fraction straddling a 1 ms
    // boundary is integrated on both sides with the same circuit state.
    template<class Log>void sample(const Triple& x,int step,int hz,Log& record){
        if(hz!=7680 && hz!=1920)throw std::runtime_error("unsupported conversion frequency");
        int left=1000;
        while(left){
            const int take=std::min(left,hz-phase);left-=take;phase+=take;
            if(take%40)throw std::runtime_error("bridge clock");
            const auto& P=kit::filter_map[hz==7680][take/40];
            for(int k=0;k<3;k++){
                double prev[]={state[k][0],state[k][1],state[k][2],state[k][3],x[k]};
                for(int j=0;j<4;j++)state[k][j]=mju_dot(P[j],prev,5);
                integral[k]+=mju_dot(P[5],prev,5);
            }
            if(phase<hz)continue;
            ++frame;digital=pending;
            for(int k=0;k<3;k++){
                const double y=gain[k]*integral[k]+offset[k]+scale*.030*normal(rng);
                const auto bin=std::clamp(std::round((y-kit::intercept[k])/kit::slope[k]),0.,4095.);
                pending[k]=bin*kit::slope[k]+kit::intercept[k];
            }
            double out[]={double(frame),double(step),digital[0],digital[1],digital[2]};
            record.write(reinterpret_cast<const char*>(out),sizeof(out));
            phase=0;integral={};
        }
    }
};
}
