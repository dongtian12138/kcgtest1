// Passive observer comparison. Read the same recorded 43 sensor/command
// values only, no action is sent and no simulated contact is accessed.
#include <cstring>
#include "wrench.hpp"
extern "C" void replay(const double* rows,long n,double* z,int mode) {
    using namespace tripod;
    Estimate e{};
    V gap{};
    int last=-1;
    for (long k=0; k<n; ++k) {
        Sample x;
        std::memcpy(&x,rows+78*k,sizeof(x));
        const auto travel=sub(x.old,x.q);
        bool reset=last!=x.index;
        if(mode==1 && x.mode==5. && x.proof==1.)reset=false;
        if(mode==2 && (x.proof==1.||x.close))reset=false;
        if(mode==3)reset=false;
        if(mode==4 && min3(x.slow)>.5)reset=false;
        gap=(last<0||reset)?travel:lowpass(gap,travel,.045);
        e.measure(x,gap);
        last=int(x.index);
        for(int i=0;i<3;i++) {
            for (const auto& a:{e.normal,e.side,e.axial,e.total,e.torque,e.risk,e.ecc,gap}) *z++=a[i];
        }
    }
}
