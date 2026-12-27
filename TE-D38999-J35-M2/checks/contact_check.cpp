// Static checks of the M2 profile and captive ring. No arm or controller.
#include "insert_load.hpp"
#include "coupling_compact.hpp"
extern "C" int verify_parts(const mjModel* m,mjData* d,double* out){
    using namespace research;
    try{
        if(m->nq!=9||m->nv!=8||m->nbody!=4)return 1;
        mj_step1(m,d);
        coupling::Inside inside;
        inside.add(m,d);
        out[0]=inside.thrust-inside.start;
        out[1]=inside.end-inside.thrust;
        bearing::Pack pack{};
        bearing::Profile profile;
        const Pose aligned{angles(0.,0.,0.),{0.,0.,-12.62}};
        pack.reset();
        profile.contacts(aligned,pack);
        out[2]=pack.stats[bearing::CLIP].active;
        out[3]=pack.stats[bearing::CLIP].pressure;
        return 0;
    }catch(...){return 2;}
}
