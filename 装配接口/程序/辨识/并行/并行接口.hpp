#pragma once
#include <cstring>
#include <stdexcept>
#include <memory>
#include <vector>
#include <cstdint>
namespace j35parallel {
struct Block {
    int count,extra,idx,pad;
    double value;
    unsigned mask[4];
};
struct Candidate {double d,x,y,z,nx,ny,nz;int bin,usable;};
static_assert(sizeof(Candidate)==64);
struct Config {double frame[12];double bands[36];};
struct Face {double xyz[12];};
static_assert(sizeof(Config)==384 && sizeof(Face)==96 && sizeof(Block)==40);
extern "C" void* create_j35(const Face*,int,const Face*,int);
extern "C" void destroy_j35(void*);
extern "C" void scan_j35(void*,int,const Config*,const void*,int,Block*,Candidate*);
struct Query {
    std::shared_ptr<void> handle;
    std::vector<Block> blocks;
    std::vector<Candidate> candidates;
    template<class M> static std::vector<Face> triangles(const M& m){
        std::vector<Face> out(m.f.size());
        for(size_t j=0;j<m.f.size();++j){
            const auto& f=m.f[j];
            for(int k=0;k<3;k++){
                for(int t=0;t<3;t++)out[j].xyz[3*k+t]=m.p[f.i[k]][t];
                out[j].xyz[9+k]=f.n[k];
            }
        }
        return out;
    }
    template<class M,class F,class P>
    void scan(int audit,const M& a,const M& b,const F& frame,const P& ids,const double *bands){
        static_assert(sizeof(F)==96 && sizeof(typename P::value_type)==8);
        if(!handle){
            auto x=triangles(a),y=triangles(b);
            handle.reset(create_j35(x.data(),x.size(),y.data(),y.size()),destroy_j35);
        }
        Config cfg{};
        std::memcpy(cfg.frame,&frame,sizeof(frame));
        if(bands)std::memcpy(cfg.bands,bands,36*sizeof(double));
        blocks.resize((ids.size()+127)/128);
        if(!audit)candidates.resize(ids.size());
        scan_j35(handle.get(),audit,&cfg,ids.data(),int(ids.size()),blocks.data(),audit?nullptr:candidates.data());
    }
};
}
