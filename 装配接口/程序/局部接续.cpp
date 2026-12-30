#include "plant.hpp"
#include <iostream>
#include <iomanip>
#include <memory>
#include <cassert>
using namespace mating;
int main(int argc,char**argv){
    if(argc!=2)return 2;
    ModelScene session;session.init(argv[1]);
    threaded::Xform t;int i=0;
    std::cout<<std::setprecision(17);
    while(std::cin.read(reinterpret_cast<char*>(&t),sizeof(t))){
        // Preserve the physical contact-pair mask across a fresh BVH.
        const auto prior=session.engaged_starts;
        session.scan(t);
        if((session.min_d< -session.penetration && !session.confirmed)||
           session.min_d<=-session.lookup_depth)throw std::runtime_error("unverified penetration");
        int count=0,verified=0;double sum=0.;
        for(const auto& q:session.contacts)if(q.d<0.){
            count++;sum+=-q.d;
            if(q.h.kind==4)verified++;
        }
        assert(session.reports>0 && session.cross.orphan==0 && session.cross.active==session.cross.covered);
        const auto& v=session.events[0];const auto& q=v.force;
        double err=-1.;int release=-1;
        if(i%150==0||i==528||i==5974||i>=10714){
            ModelScene cold;cold.init(argv[1]);cold.engaged_starts=prior;cold.scan(t);
            assert(session.engaged_starts==cold.engaged_starts&&session.reports==cold.reports);
            const auto& f=cold.events[0].force;
            err=std::max({std::abs(f.d-q.d),std::sqrt((f.n-q.n).norm2()),std::sqrt((f.p-q.p).norm2())});
            auto away=t;away.p=away.p-q.n*(-q.d+1.e-6);cold.scan(away);
            release=(cold.engaged_starts&(1u<<(3*v.a+v.b)))==0;
        }
        std::cout<<i++<<" "<<session.engaged_starts<<" "<<session.confirmed<<" "
          <<session.original_min<<" "<<session.min_d<<" "<<-q.d<<" "<<session.pitch(q)<<" "
          <<v.a<<" "<<v.b<<" "<<count<<" "<<verified<<" "<<sum<<" "<<err<<" "<<release<<"\n";
    }
    return std::cin.eof()?0:3;
}
