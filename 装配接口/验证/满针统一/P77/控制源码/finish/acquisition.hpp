// Distinguish the starting thread search from loss of purchase on
// an already travelling ring. No contact index or simulated part pose.
#pragma once
#include "observer.hpp"
namespace mating {
struct Acquisition {
    int resolving_strokes=0;
    double allowance=0.,advance=0.;
    bool travelling=false;
    Acquisition(const double* plan,const double* log,int n,int width,const across::Feed& feed,
                double encoder){
        advance=feed.lower();
        for(int j=0;j<n;j++)if(plan[j*width]==6.){
            // Only controller records. 16 is signed roll demand, 19 is
            // the measured advance within a grasp. A rewind cannot count.
            const auto* history=log+j*width;
            if(history[16]>0. && history[19]>=2.*encoder-1.e-8)++resolving_strokes;
            // Entire free float + commanded elastic following allowance.
            allowance=1.+plan[j*width+17];
        }
        travelling=(resolving_strokes>=2 && advance>allowance);
    }
};
} // namespace mating
