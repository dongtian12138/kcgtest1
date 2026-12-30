// Compare the native L collision list with and without conservative BVH
// pruning. No actuator or integration loop. Only sampled positions are read.
#include "内壁.hpp"
#include <time.h>
#include <cstring>
#include <vector>
#include <array>
#include <algorithm>
namespace {
double elapsed_cpu(){
    timespec q{};clock_gettime(CLOCK_THREAD_CPUTIME_ID,&q);
    return q.tv_sec*1.e6+q.tv_nsec*1.e-3;
}
struct Hit {
    int a,b,dim;
    std::array<double,22> data;
    explicit Hit(const mjContact& c):a(c.geom[0]),b(c.geom[1]),dim(c.dim) {
        std::copy_n(c.pos,3,data.begin());std::copy_n(c.frame,9,data.begin()+3);
        std::copy_n(c.friction,5,data.begin()+12);
        data[17]=c.dist;data[18]=c.includemargin;data[19]=c.mu;
        std::copy_n(c.solref,2,data.begin()+20);
    }
    bool operator==(const Hit& other)const{return a==other.a&&b==other.b&&dim==other.dim&&data==other.data;}
};
}
extern "C" int sample_compare(mjModel*m,mjData*d,const double*poses,int n,double*result){
    separating::Cylinder h;
    separating::Cylinder::Scoped scope(h,m,d,true);
    if(!scope.used)return 1;
    guide_bvh::Prune search;
    std::vector<Hit> ordinary,pruned;
    int contacts=0,nonempty=0;
    std::fill_n(result,6,0.);
    // Alternate the order to avoid always giving either method warm data.
    for(int j=0;j<n;j++){
        for(int repeat=0;repeat<2;repeat++){
            bool test=(j+repeat)%2;
            std::copy_n(poses+31*j+1,30,d->qpos);
            d->time=poses[31*j];mj_kinematics(m,d);h.update();
            const double start=elapsed_cpu();
            if(test) search.step1(m,d,h);else mj_step1(m,d);
            result[test]+=elapsed_cpu()-start;
            auto& data=test?pruned:ordinary;
            data.clear();
            for(int k=0;k<d->ncon;k++)data.emplace_back(d->contact[k]);
        }
        if(ordinary!=pruned)return j+2;
        contacts+=int(ordinary.size());nonempty+=!ordinary.empty();
    }
    result[2]=double(contacts);result[3]=double(nonempty);
    result[4]=double(search.retained);result[5]=double(search.calls);
    return 0;
}
