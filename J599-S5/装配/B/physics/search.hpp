#pragma once
#include "cable_surface.hpp"
namespace strand {
// The reference 25 mm transition follows R=R0+(R1-R0)*(3u²-2u³).
// Far from the fan use constant radius capsules; the first two links use
// subcapsules to enclose the local taper without expanding the full stem.
inline double outerRadius(double r,double fan,double index){
    const double u=std::min(index*.5,1.);
    return fan+(r-fan)*u*u*(3.-2.*u);
}
struct Pair {
    Pt radial{},hand{};
    double gap=1.e10;
    double s=0.;
    int seg=-1,link=-1,face=-1;
};
struct Near {
    Safe cache[parts][32]{};
    template<class CB>
    void scan(const Surfaces& g,int link,const Pt* x,double r,double fan,double margin,CB contact,int split=12){
        for(int i=0;i<32;i++){
            auto& z=cache[link][i];
            double radius=outerRadius(r,fan,i);
            const Hit first=z.query(g.link[link],x[i],x[i+1],radius,margin,true);
            if(first.dd>=(radius+margin)*(radius+margin) || first.face<0)continue;
            Pair p;p.link=link;p.seg=i;
            auto assess=[&](const Hit& h,double t,double rr){
                const double d=std::sqrt(h.dd);
                if(h.face>=0 && d-rr<p.gap){
                    p.gap=d-rr;p.s=t;p.radial=h.point;p.hand=h.surface;p.face=h.face;
                }
            };
            if(i>=2)assess(first,first.s,r);
            else {
                const Pt dir=times(1./split,sub(x[i+1],x[i]));
                for(int k=0;k<split;++k){
                    const Pt a=add(x[i],times(k,dir));
                    double rr=outerRadius(r,fan,i+double(k)/split);
                    const auto h=z.query(g.link[link],a,add(a,dir),rr,margin,false);
                    assess(h,(k+h.s)/split,rr);
                }
            }
            if(p.gap<margin)contact(p);
        }
    }
};
inline Pt local(const double* R,Pt delta){
    return {R[0]*delta[0]+R[3]*delta[1]+R[6]*delta[2],R[1]*delta[0]+R[4]*delta[1]+R[7]*delta[2],R[2]*delta[0]+R[5]*delta[1]+R[8]*delta[2]};
}
inline Pt global(const double* R,Pt x){
    return {R[0]*x[0]+R[1]*x[1]+R[2]*x[2],R[3]*x[0]+R[4]*x[1]+R[5]*x[2],R[6]*x[0]+R[7]*x[1]+R[8]*x[2]};
}
} // namespace strand
