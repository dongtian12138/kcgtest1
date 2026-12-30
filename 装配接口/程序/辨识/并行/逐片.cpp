#include "cpu/check.hpp"
#define threaded gthread
#define sheets gaudit
#include "gpu/check.hpp"
#undef threaded
#undef sheets
#include <fstream>
#include <stdexcept>
#include <vector>
#include <cstring>
#include <cstdio>
#include <memory>
using namespace std;
using j35parallel::Candidate;
extern "C" void raw_j35(void*,int,const void*,const void*,int,Candidate*);
void require(bool x,const char* k){if(!x)throw runtime_error(k);}
template<class A,class B> bool veq(const A& a,const B& b){return a.x==b.x&&a.y==b.y&&a.z==b.z;}
template<class A,class B> void peq(const A&a,const B&b){
    require(a.d==b.d,"gap");
    if(a.d>1.e5)return;
    require(veq(a.n,b.n)&&veq(a.p,b.p),"witness");
    require(a.h.kind==b.h.kind&&a.h.a==b.h.a&&a.h.b==b.h.b,"feature identity");
}
int main(int argc,char**argv){
    if(argc!=3)return 2;
    threaded::Scene physical;gthread::Scene gpu;
    sheets::Audit audit;gaudit::Audit other;
    for(auto r:{0,1})if(r){physical.init(argv[1]);audit.init(argv[1]);}else{gpu.init(argv[1]);other.init(argv[1]);}
    ifstream in(argv[2],ios::binary);require(in.good(),"frames");
    threaded::Xform x;
    puts("frame,active,contacts,extra,closest,proper,cut_length,candidates,audit_candidates,cross_gpu,audit_gpu,border,supplementary,rebuilt");
    int i=0;
    while(in.read((char*)&x,sizeof(x))){
        gthread::Xform y;memcpy(&y,&x,sizeof(x));
        int border=0,extra=0;
        auto prev=physical.scans;
        auto motion=physical.frame.bound(x,physical.A.radius);
        physical.scan(x);gpu.scan(y);
        auto a=audit.scan(x);auto b=other.scan(y);
        require(a.pairs==b.pairs&&a.proper==b.proper&&a.length==b.length&&a.ia==b.ia&&a.ib==b.ib,"mesh audit");
        auto p=physical.cross;auto q=gpu.cross;
        require(p.active==q.active&&p.filled==q.filled&&p.projected==q.projected&&p.grazing==q.grazing&&p.orphan==q.orphan&&p.covered==q.covered&&p.depth==q.depth,"coverage");
        require(physical.min_d==gpu.min_d&&physical.contacts.size()==gpu.contacts.size(),"contacts");
        for(size_t k=0;k<physical.contacts.size();k++)peq(physical.contacts[k],gpu.contacts[k]);
        int n=0;
        if(prev!=physical.scans){
            require(physical.islands.size()==gpu.islands.size(),"island count");
            for(size_t k=0;k<physical.islands.size();k++){
                const auto& e=physical.islands[k];const auto& f=gpu.islands[k];
                require(e.lo==f.lo&&e.hi==f.hi&&e.next==f.next,"axial island");peq(e.q,f.q);
            }
            const auto& pairs=(motion<.00005?physical.quiet:physical.nearby).pairs;
            const auto& g=(motion<.00005?gpu.quiet:gpu.nearby).pairs;
            n=int(pairs.size());require(pairs.size()==g.size()&&(!n||!memcmp(g.data(),pairs.data(),n*sizeof(pairs[0]))),"first ids");
            if(n){
                auto &query=gpu.device_check;
                if(!query.handle){double z[36];fill_n(z,36,1.e30);query.scan(0,gpu.A,gpu.B,y,g,z);}
                vector<Candidate> w(n);
                raw_j35(query.handle.get(),0,&x,pairs.data(),n,w.data());
                for(int j=0;j<n;j++){
                    auto h=pairs[j];auto A=physical.worldA(h.a),B=physical.worldB(h.b);
                    const auto& c=w[j];
                    bool hit=physical.intersect(A,B);
                    require(hit==bool(c.usable),"per pair intersection");
                    if(!hit)continue;
                    auto pt=physical.sheet(A,B,h);
                    require(pt.d==c.d && pt.p.x==c.x&&pt.p.y==c.y&&pt.p.z==c.z&&pt.n.x==c.nx&&pt.n.y==c.ny&&pt.n.z==c.nz,"per pair pressure");
                    if(pt.d<=1.e-8){
                        if(c.bin<0)++border;
                        else require(physical.slot(pt)%12==c.bin,"sector");
                    }
                }
                if(n>=512)extra=gpu.retry.size();
            }
        }
        const auto& pairs=audit.layers[3].ids;const auto& ids=other.layers[3].ids;
        int m=int(pairs.size());
        require(pairs.size()==ids.size()&&(!m||!memcmp(ids.data(),pairs.data(),m*sizeof(pairs[0]))),"second ids");
        if(m){
            auto &query=other.other_check;
            if(!query.handle)query.scan(1,other.A,other.B,y,ids,nullptr);
            vector<Candidate> w(m);raw_j35(query.handle.get(),1,&x,pairs.data(),m,w.data());
            for(int j=0;j<m;j++){
                auto h=pairs[j];auto A=audit.triangle(h.i);const auto& B=audit.fixed[h.j];bool hit=sheets::close(A,B,sheets::eps);
                require(hit==bool(w[j].usable),"per pair separation");
                if(hit)require(sheets::length(A,B)==w[j].d,"per pair cut");
            }
        }
        printf("%i,%i,%zu,%i,%.17g,%.0f,%.17g,%i,%i,%i,%i,%i,%i,%li\n",i++,p.active,physical.contacts.size(),p.filled,physical.min_d,a.proper,a.length,n,m,n>=512,m>=512,border,extra,physical.builds);
        fflush(stdout);
    }
    require(in.eof()&&i>0,"short");
}
