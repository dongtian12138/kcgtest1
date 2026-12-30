// Same double-precision feature tests as the registered host, using unordered
// parallel work only for independent pairs. Pair-order and ties are preserved.
#include "parallel.hpp"
#include <cuda_runtime.h>
#include <cmath>
#include <algorithm>
#include <string>
#include <stdexcept>
#include <cstdio>
namespace j35parallel {
using std::min;using std::max;
#include "functions.inc"
static_assert(sizeof(Tri)==96 && sizeof(Xform)==96);
constexpr int W=128;
struct Task {int count,other,idx;double value;};
template<bool audit>
__global__ void compareFaces(const Tri* A,const Tri* B,const Pair* pairs,int n,Xform frame,Config cfg,Block* result,Candidate* points) {
    const int lane=threadIdx.x,k=blockIdx.x*W+lane;
    Task item{0,0,k,0.};
    bool retry=false;
    if(k<n){
        auto h=pairs[k];
        const Tri& before=A[h.a];
        const Tri a{{frame.map(before.p[0]),frame.map(before.p[1]),frame.map(before.p[2])},frame.rot(before.n)};
        const Tri& b=B[h.b];
        if constexpr (audit) {
            T x{a.p[0],a.p[1],a.p[2],a.n},y{b.p[0],b.p[1],b.p[2],b.n};
            if(close(x,y,eps)){
                item.count=1;item.value=length(x,y);
                item.other=int(item.value>eps);
            }
        }else if(intersect(a,b)){
            auto p=sheet(a,b,h);
            bool covered=false;int sector=-1;
            if(p.d<=1.e-8 && isfinite(p.d) && p.n.norm2()>=.999999 && p.p.x*p.p.x+p.p.y*p.p.y>1.){
                // If a sector boundary could matter, the CPU makes that
                // decision. No device-selected position ever becomes a force.
                double ph=(atan2(p.p.y,p.p.x)+3.141592653589793)*(12./(2.*3.141592653589793));
                int cell=int(ph);
                if(cell>=0 && cell<12 && ph-cell>1.e-7 && ph-cell<1.-1.e-7){
                    sector=cell;
                    for(int j=cell;j<36;j+=12)
                        if(fabs(cfg.bands[j]-p.p.z)<=(7.62/3.)*.5)covered=true;
                }
            }
            if(covered){
                item.count=1;item.other=int(p.d>=0.);item.value=max(0.,-p.d);
            }else{
                retry=true;
                points[k]={p.d,p.p.x,p.p.y,p.p.z,p.n.x,p.n.y,p.n.z,sector,sector>=0};
            }
        }
    }
    auto& out=result[blockIdx.x];
    unsigned bits=__ballot_sync(0xffffffff,retry);
    if(!(lane%32))out.mask[lane/32]=bits;
    __shared__ Task tmp[W];
    tmp[lane]=item;
    __syncthreads();
    for(int s=W/2;s>0;s>>=1){
        if(lane<s){
            auto& x=tmp[lane];const auto& y=tmp[lane+s];
            x.count+=y.count;x.other+=y.other;
            if(x.value<y.value || (x.value==y.value && y.idx<x.idx)){
                x.value=y.value;x.idx=y.idx;
            }
        }
        __syncthreads();
    }
    if(!lane){
        out.value=tmp[0].value;out.idx=tmp[0].idx;
        out.count=tmp[0].count;out.extra=tmp[0].other;out.pad=0;
    }
}
static void ok(cudaError_t status){
    if(status!=cudaSuccess)throw std::runtime_error(std::string("J35 CUDA geometry: ")+cudaGetErrorString(status));
}
struct Buffer {
    Tri *a=nullptr,*b=nullptr;
    Pair *input=nullptr;
    Block *output=nullptr;
    Candidate *rows=nullptr;
    int room=0;
    void grow(int n){
        if(n<=room)return;
        if(input){ok(cudaFree(input));input=nullptr;}
        if(output){ok(cudaFree(output));output=nullptr;}
        if(rows){ok(cudaFree(rows));rows=nullptr;}
        room=std::max(65536,n*2);
        ok(cudaMalloc(&rows,sizeof(Candidate)*room));
        ok(cudaMalloc(&input,sizeof(Pair)*room));
        ok(cudaMalloc(&output,sizeof(Block)*((room+W-1)/W)));
    }
    ~Buffer(){if(a)cudaFree(a);if(b)cudaFree(b);if(input)cudaFree(input);if(output)cudaFree(output);if(rows)cudaFree(rows);}
};
extern "C" void* create_j35(const Face* a,int na,const Face* b,int nb){
    std::unique_ptr<Buffer> p(new Buffer);
    ok(cudaMalloc(&p->a,na*sizeof(Tri)));
    ok(cudaMalloc(&p->b,nb*sizeof(Tri)));
    ok(cudaMemcpy(p->a,a,na*sizeof(Tri),cudaMemcpyHostToDevice));
    ok(cudaMemcpy(p->b,b,nb*sizeof(Tri),cudaMemcpyHostToDevice));
    return p.release();
}
extern "C" void destroy_j35(void* handle){delete static_cast<Buffer*>(handle);}
extern "C" void scan_j35(void* h,int audit,const Config* config,const void* ids,int n,Block* blocks,Candidate* points){
    auto* u=static_cast<Buffer*>(h);
    if(n<=0)return;
    u->grow(n);
    int grid=(n+127)/128;Xform x;
    std::memcpy(&x,config->frame,sizeof(x));
    ok(cudaMemcpy(u->input,ids,n*sizeof(Pair),cudaMemcpyHostToDevice));
    if(audit)compareFaces<true><<<grid,W>>>(u->a,u->b,u->input,n,x,*config,u->output,nullptr);
    else compareFaces<false><<<grid,W>>>(u->a,u->b,u->input,n,x,*config,u->output,u->rows);
    ok(cudaGetLastError());
    ok(cudaMemcpy(blocks,u->output,sizeof(Block)*grid,cudaMemcpyDeviceToHost));
    if(!audit)ok(cudaMemcpy(points,u->rows,n*sizeof(Candidate),cudaMemcpyDeviceToHost));
}
}
