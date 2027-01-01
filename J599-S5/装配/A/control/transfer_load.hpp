// The transfer is an ordered event, not simultaneous grip and free motion.
// At a bevel the radial squeeze can itself sustain a substantial axial load.
#pragma once
#include "wrench.hpp"
namespace tripod {
struct Transfer {
    int n=0,hot=0,trigger=-1;
    // Mean of a contiguous trailing 100 ms interval in controller time.
    std::array<double,24> f{},m{},roll{};
    std::array<V,24> b{};
    double force=0.,moment=0.,angle=0.,drop=0.,brake=0.,braked_moment=0.;
    V flex{};
    bool drain=false,witness=false;
    void add(int step,double axial,double twist,double phi,const V& sample,
              double brake_force,double brake_moment,double threshold,double sf,double sm,double band){
        if(drain)return;
        const int k=n++%24;
        force+=(axial-f[k])/24.;moment+=(twist-m[k])/24.;
        angle+=(phi-roll[k])/24.;f[k]=axial;m[k]=twist;roll[k]=phi;
        for(int i=0;i<3;i++)flex[i]+=(sample[i]-b[k][i])/24.;
        b[k]=sample;
        if(n<24)return;
        brake=brake_force;braked_moment=brake_moment;
        // Monitor the *actual* reduction in external support under light
        // forward bias. The three bridges must still resolve grip during
        // this transition. The final vote comes only after the hand is free.
        drop=brake-force;
        const double low=3.*sf;
        const double significant=3.*std::sqrt(2.)*sf;
        witness=(brake>threshold+low && drop>significant &&
                 force+low<.5*(brake+threshold) && force>low &&
                 moment>3.*sm && min3(flex)>band);
        if(witness || n>=int(3.*240.)){drain=true;trigger=step;}
    }
    bool open(double axial,double twist,V bend,double sf,double sm,double band,double light)const{
        return witness && std::abs(axial)+3.*sf<light && std::abs(twist)<3.*std::sqrt(2.)*sm+.0005 &&
            min3(bend)>-band && max3(bend)<band;
    }
};
}
