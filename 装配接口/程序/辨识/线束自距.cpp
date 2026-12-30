// Exact segment candidate upper bound, certified with its own separating
// projection. Even a degenerate line-line solve cannot overstate clearance.
#include <array>
#include <cmath>
#include <algorithm>
using P=std::array<double,3>;
inline P pt(const double*x){return {x[0],x[1],x[2]};}
inline P sub(const P&a,const P&b){return {a[0]-b[0],a[1]-b[1],a[2]-b[2]};}
inline double dot(const P&a,const P&b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
inline double clip(double x){return std::max(0.,std::min(1.,x));}
struct Witness {double hi=1e9,lo=0.,s=0.,t=0.;P vec{};};
Witness bounds(const P&A,const P&B,const P&C,const P&D){
    P u=sub(B,A),v=sub(D,C),w=sub(A,C);
    double a=dot(u,u),b=dot(u,v),c=dot(v,v),d=dot(u,w),e=dot(v,w);
    Witness r;
    auto offer=[&](double s,double t){
        P x;for(int i=0;i<3;i++)x[i]=w[i]+s*u[i]-t*v[i];
        double z=dot(x,x);
        if(z<r.hi){r.hi=z;r.s=s;r.t=t;r.vec=x;}
    };
    offer(0.,clip(e/c));offer(1.,clip((e+b)/c));
    offer(clip(-d/a),0.);offer(clip((b-d)/a),1.);
    double den=a*c-b*b;
    if(den>a*c*1.e-15){
        double s=(b*e-c*d)/den,t=(a*e-b*d)/den;
        if(s>=0.&&s<=1.&&t>=0.&&t<=1.)offer(s,t);
    }
    r.hi=std::sqrt(r.hi);
    if(r.hi>1.e-15){
        // The endpoint support values enclose the two complete segments.
        r.lo=std::max(0.,(dot(w,r.vec)+std::min(0.,dot(u,r.vec))-std::max(0.,dot(v,r.vec)))/r.hi);
    }
    return r;
}
extern "C" int clearance(const double* data,int count,int stride,const double *motion,double radius,double fan,double* out){
    if(stride!=240||count<1||radius<=0.||radius>fan)return 1;
    for(int n=0;n<count;n++){
        const auto* x=data+n*stride+32;P v[33];
        for(int i=0;i<33;i++)v[i]=pt(x+3*i);
        auto* row=out+n*24;
        for(int k=0;k<3;k++){row[8*k]=row[8*k+1]=row[8*k+2]=1.e9;row[8*k+7]=0.;}
        for(int i=0;i<32;i++)for(int j=i+3;j<32;j++){
            auto h=bounds(v[i],v[i+1],v[j],v[j+1]);
            if(!std::isfinite(h.lo)||!std::isfinite(h.hi)||h.hi+1e-9<h.lo)return 2;
            for(int k=0;k<3;k++){
                if(k==1&&!(i<2&&j>=6))continue;
                double* z=row+8*k;
                double rsum=((k==1||(k==2&&i<2))?fan:radius)+radius;
                const double guarded=h.lo-rsum-2.*motion[n]-1e-7;
                z[1]=std::min(z[1],h.lo-rsum-1e-7);z[2]=std::min(z[2],h.hi-rsum+1e-7);
                if(guarded<z[0]){z[0]=guarded;z[3]=i;z[4]=j;z[5]=h.s;z[6]=h.t;}
                z[7]=std::max(z[7],h.hi-h.lo);
            }
        }
    }
    return 0;
}
