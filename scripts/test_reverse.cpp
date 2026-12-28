#include "backoff.hpp"
#include <cassert>
#include <cstdio>
#include <iostream>
#include <iomanip>
#include <random>
using namespace rewind_sense;
int main(int argc,char**){
    if(argc>1){
        int count;double dz;
        std::cout<<std::setprecision(17);
        while(std::cin>>count>>dz){
            History h;double a,m;
            for(int j=0;j<count;j++){std::cin>>a>>m;h.sample(a,m);}
            auto e=h.resolve(dz,.005,.1);
            std::cout<<e.mode<<' '<<e.angle<<' '<<e.unc<<' '<<e.z<<' '<<e.zu<<' '<<e.all.ratio<<' '<<e.left.ratio<<' '<<e.right.ratio
                     <<' '<<e.all.reduction<<' '<<e.all.runner<<' '<<e.all.rms<<'\n';
        }
        return 0;
    }
    std::mt19937_64 g(39125);std::normal_distribution<double> rng;
    int n=0;
    for(double gain:{0.,.4,.6,.8,.95,1.})for(double offset:{0.,1.2,2.1}){
        History h;
        for(int k=0;k<=1034;k++){
            double a=56.*k/1034.,m=-.38-.0007*a+.08*std::sin(6.283185307179586*gain*a/period+offset)+.005*rng(g);
            h.sample(.1*std::round(a*10.),m);
        }
        auto e=h.resolve(-.3,.005,.1);
        if(gain==0.)assert(e.mode==2&&e.angle==0.);
        else{assert(e.mode==1&&std::abs(e.angle+56.*gain)<.15);assert(e.z>=-.3&&e.z<=0.);}
        ++n;
    }
    History x;for(int i=0;i<48;++i)x.sample(.1*i,.75);
    assert(x.resolve(-.3,.005,.1).mode==2);
    std::cout<<n<<" quantized noisy harmonic cases, stall and short window PASS\n";
}
