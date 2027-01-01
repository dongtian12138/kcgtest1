#include "cable_surface.hpp"
namespace strand {
struct Build {
    std::vector<Face> xyz;std::vector<Box> box;
    int make(int i,int j){
        Box a,b;
        for(int k=i;k<j;++k){
            auto& t=xyz[k];a.include(t.a);a.include(t.b);a.include(t.c);
            b.include(add(t.a,add(t.b,t.c)));
        }
        const int idx=int(box.size());box.push_back(a);
        if(j-i<=6){box[idx].index=i;box[idx].count=j-i;return idx;}
        int mid=(i+j)/2,dim=0;
        for(int k=1;k<3;++k)if(b.hi[k]-b.lo[k]>b.hi[dim]-b.lo[dim])dim=k;
        std::nth_element(xyz.begin()+i,xyz.begin()+mid,xyz.begin()+j,[dim](const Face& a,const Face& b){
            return a.a[dim]+a.b[dim]+a.c[dim]<b.a[dim]+b.b[dim]+b.c[dim];
        });
        const int l=make(i,mid),r=make(mid,j);
        box[idx].left=l;box[idx].right=r;
        return idx;
    }
};
}
int main(int argc,char** argv){
    using namespace strand;
    if(argc!=2)return 1;
    auto* fp=fopen(argv[1],"wb");
    if(!fp||std::fwrite(&marker,8,1,fp)!=1)return 2;
    static_assert(sizeof(Box)==64&&sizeof(Face)==72);
    for(int i=0;i<parts;++i){
        uint64_t n;
        if(std::fread(&n,8,1,stdin)!=1||n<1||n>3000000)return 3;
        Build a;a.xyz.resize(n);if(std::fread(a.xyz.data(),sizeof(Face),n,stdin)!=n)return 4;
        a.make(0,n);uint64_t m=a.box.size();
        if(std::fwrite(&n,8,1,fp)!=1||std::fwrite(&m,8,1,fp)!=1)return 5;
        if(std::fwrite(a.xyz.data(),sizeof(Face),n,fp)!=n||std::fwrite(a.box.data(),sizeof(Box),m,fp)!=m)return 6;
    }
    return int(std::fclose(fp)!=0);
}
