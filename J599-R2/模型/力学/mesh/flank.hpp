#pragma once
#include "surface.hpp"
namespace j599 {
// BB and DD analytic normals. In the ring's Rx(pi) frame, the sign of
// axial coordinate and azimuth are both reversed; the helix stays right-handed.
// Interior flank against a boundary uses the smooth side, not the bisector
// of one of the several faces meeting at the opposite tooth edge.
struct Flank {
    using V=threaded::V;
    static constexpr double pitch=2.54,k=1.7320508075688772935,h=7.62/(2.*3.14159265358979323846);
    static constexpr double main_phase=1.0182090179955439,ring_phase=0.;
    static V from_patch(V p,bool external,double tol,bool edge=false) {
        double safe=edge?-tol:tol;
        const double r=std::hypot(p.x,p.y);
        const double rlo=external?19.5707:19.9644,rhi=external?20.5359:20.8153,rp=external?20.1168:20.2819;
        if(r<rlo+safe||r>rhi-safe)return {};
        const double q=std::remainder(p.z-h*std::atan2(p.y,p.x)-(external?main_phase:-ring_phase),pitch);
        if(std::abs(pitch/4.-(r-rp)/k-std::abs(q))>1.3*tol)return {};
        if(external){
            const double first=-.254-(pitch*.25-(rlo-rp)/k)-.055740935*(r-rlo)/(rhi-rlo);
            if(first-(p.z-q)<safe*.12 || p.z < -8.636-.48*(rhi-r)/(rhi-rlo)+safe)return {};
        }else{
            if(-p.z<6.3754+(rhi-r)/k+1.2*safe||-p.z>14.5+.36*(r-rlo)/(rhi-rlo)-1.2*safe)return {};
        }
        const double c=p.x/r,s=p.y/r,a=std::copysign(k,q);
        return V{c+a*h*s/r,s-a*h*c/r,a}.unit();
    }
    static V normal(const threaded::Xform& a_to_b,const threaded::Point& u) {
        // A normal estimate is refined only when collision is already present or near.
        // Distances and continuous crossing checks remain unchanged.
        const double tol=.0013+2.*std::abs(u.d);
        V a=a_to_b.rot(from_patch(a_to_b.unmap(u.p),true,tol)),b=from_patch(u.p,false,tol);
        if(a.norm2()+b.norm2()<.9){
            // At the crest cut against an edge, smooth interiors may be absent.
            // If both adjoining flank normals coincide, that direction is in BOTH
            // local normal cones. A chord-end average need not be in either.
            const double eg=.0006+1.5*std::abs(u.d);
            a=a_to_b.rot(from_patch(a_to_b.unmap(u.p),true,eg,true));
            b=from_patch(u.p,false,eg,true);
            if(a.dot(b)<.99985)return u.n;
        }
        if(a.norm2()>.9 && b.norm2()>.9 && a.dot(b)<.996)return u.n;
        V n=(a+b).unit();
        if(n.dot(u.n)<.35)return u.n;
        return n;
    }
};
}
