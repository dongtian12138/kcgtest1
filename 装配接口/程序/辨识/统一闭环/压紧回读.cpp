// Passive reconstruction strictly upstream of the positive clamp.
// Only the first 43 delivered values and the recorded grip phase are inputs.
#include <cstring>
#include "load_guard.hpp"

extern "C" void before_link(const double* stream,const unsigned char* flat,long n,double* dst) {
    using namespace tripod;
    static_assert(sizeof(Sample)==43*sizeof(double));
    static_assert(sizeof(Output)==35*sizeof(double));
    Supervisor servo{};
    fresh_proof=false;
    for(long i=0;i<n;++i){
        Sample row;
        std::memcpy(&row,stream+78*i,sizeof(row));
        flat_finish=flat[i]!=0;
        const Output p=servo.update(row);
        std::memcpy(dst+35*i,&p,sizeof(p));
    }
}
