// Extra diagnostics built into a separate executable, never into the controller.
#include "overlap.cu"
namespace j35parallel {
__global__ void pair_test(const Tri* A,const Tri* B,const Pair* ids,int n,Xform f,Candidate* out,int audit){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    auto h=ids[i];
    auto&r=A[h.a];auto&b=B[h.b];
    Tri a{{f.map(r.p[0]),f.map(r.p[1]),f.map(r.p[2])},f.rot(r.n)};
    Candidate c{};
    if(audit){
        T e{a.p[0],a.p[1],a.p[2],a.n},g{b.p[0],b.p[1],b.p[2],b.n};
        c.usable=close(e,g,eps);
        if(c.usable)c.d=length(e,g);
    }else{
        c.usable=intersect(a,b);
        if(c.usable){
            Point p=sheet(a,b,h);c={p.d,p.p.x,p.p.y,p.p.z,p.n.x,p.n.y,p.n.z,-1,1};
            double ph=(atan2(p.p.y,p.p.x)+3.141592653589793)*(12./(2.*3.141592653589793));
            int j=int(ph);if(j>=0&&j<12&&ph-j>1.e-7&&ph-j<1.-1.e-7)c.bin=j;
        }
    }
    out[i]=c;
}
extern "C" void raw_j35(void* handle,int mode,const void* frame,const void* pairs,int n,Candidate* out){
    if(!n)return;
    auto* u=static_cast<Buffer*>(handle);
    u->grow(n);Xform f;std::memcpy(&f,frame,sizeof(f));
    ok(cudaMemcpy(u->input,pairs,n*sizeof(Pair),cudaMemcpyHostToDevice));
    pair_test<<<(n+127)/128,128>>>(u->a,u->b,u->input,n,f,u->rows,mode);
    ok(cudaGetLastError());
    ok(cudaMemcpy(out,u->rows,n*sizeof(Candidate),cudaMemcpyDeviceToHost));
}
}
