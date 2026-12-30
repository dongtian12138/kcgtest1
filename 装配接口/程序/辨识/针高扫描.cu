// One block for a fixed spatial distribution and 128 adjacent depth bins.
// Each thread accumulates terminals in the same order, double precision.
// This is an independent component sensitivity test. Never an on-line load.
#include <cuda_runtime.h>
#include <cmath>
#include <algorithm>
#include <vector>
#include <stdexcept>
#include <cstdio>
#include <chrono>
#include <cstring>
#define CUDA(x) do {auto status=(x);if(status!=cudaSuccess) {std::fprintf(stderr,"%s\n",cudaGetErrorString(status));return 1;}} while(0)
static constexpr int pins=128,block=128;
struct Stat {double peak,arm;int pos,at;};
__global__ void tiles(const double* law,const double* xy,const double* offset,
                      int m,int ndepth,double start,double pitch,Stat* out){
    int col=threadIdx.x,k=blockIdx.x*block+col,s=blockIdx.y;
    double F=0.,X=0.,Y=0.;
    if(k<ndepth){
        const double d=start+k*pitch;
        for(int i=0;i<pins;i++){
            double t=(d-offset[s*pins+i]-law[0])/pitch;
            int a=max(0,min(int(t),m-2));
            double f=(t<0.)?0.:(law[1+a]+fmin(1.,t-a)*(law[2+a]-law[1+a]));
            F+=f;X+=f*xy[2*i+1];Y-=f*xy[2*i];
        }
    }else F=-1.;
    __shared__ Stat values[block];
    values[col]={F,sqrt(X*X+Y*Y),k,k};
    __syncthreads();
    for(int stride=block/2;stride;stride/=2){
        if(col<stride){
            const auto b=values[col+stride];auto& v=values[col];
            if(b.peak>v.peak||(b.peak==v.peak&&b.pos<v.pos)){v.peak=b.peak;v.pos=b.pos;}
            if(b.arm>v.arm||(b.arm==v.arm&&b.at<v.at)){v.arm=b.arm;v.at=b.at;}
        }
        __syncthreads();
    }
    if(col==0)out[s*gridDim.x+blockIdx.x]=values[0];
}
int main(int argc,char **argv){
    if(argc!=3)return 2;
    int shape[3];double axis[2];
    auto f=std::fopen(argv[1],"rb");if(!f||fread(shape,sizeof(shape),1,f)!=1||fread(axis,sizeof(axis),1,f)!=1)return 2;
    int n=shape[0],m=shape[1],d=shape[2];
    if(!(n>0&&n<40000&&m>2&&m<=5000&&d>0&&d<8192&&axis[1]>0.))return 3;
    std::vector<double> in(1+m+2*pins+pins*n);
    size_t bytes=in.size()*sizeof(double);if(fread(in.data(),bytes,1,f)!=1||fgetc(f)!=EOF)return 4;
    fclose(f);
    int count=(d+block-1)/block;
    std::vector<Stat> result(n*count);
    double *data=nullptr;Stat *out=nullptr;
    cudaDeviceProp prop{};CUDA(cudaGetDeviceProperties(&prop,0));
    size_t free=0,total=0;CUDA(cudaMemGetInfo(&free,&total));
    size_t prior=bytes+result.size()*sizeof(Stat);if(prior>(64u<<20)||free<prior+(256u<<20))return 5;
    CUDA(cudaMalloc(&data,bytes));CUDA(cudaMalloc(&out,result.size()*sizeof(Stat)));
    CUDA(cudaMemcpy(data,in.data(),bytes,cudaMemcpyHostToDevice));
    auto t=std::chrono::steady_clock::now();
    // Bounded kernels avoid monopolizing a display adapter.
    for(int i=0;i<n;i+=64){
        tiles<<<dim3(count,std::min(64,n-i)),block>>>(data,data+1+m,data+1+m+2*pins+pins*i,m,d,axis[0],axis[1],out+count*i);
        CUDA(cudaGetLastError());CUDA(cudaDeviceSynchronize());
    }
    auto end=std::chrono::steady_clock::now();
    CUDA(cudaMemcpy(result.data(),out,result.size()*sizeof(Stat),cudaMemcpyDeviceToHost));CUDA(cudaFree(out));CUDA(cudaFree(data));
    f=std::fopen(argv[2],"wb");if(!f)return 6;
    for(int i=0;i<n;i++){
        auto best=result[i*count];
        for(int j=1;j<count;j++){
            auto q=result[i*count+j];
            if(q.peak>best.peak){best.peak=q.peak;best.pos=q.pos;}
            if(q.arm>best.arm){best.arm=q.arm;best.at=q.at;}
        }
        double row[]={best.peak,axis[0]+axis[1]*best.pos,best.arm,axis[0]+axis[1]*best.at};
        if(fwrite(row,sizeof(row),1,f)!=1)return 7;
    }
    if(fclose(f)!=0)return 8;
    std::printf("%s\n%zu\n%.6g\n",prop.name,prior,std::chrono::duration<double>(end-t).count());
    return 0;
}
