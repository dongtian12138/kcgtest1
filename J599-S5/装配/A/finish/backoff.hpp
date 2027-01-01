// Motion observed through the delivered wrist packets. No plant dependency.
// Angles in degrees. A *positive* change of wrist roll is the loosening direction.
#pragma once
#include <algorithm>
#include <cmath>
#include <vector>
#include <array>
#include <stdexcept>
namespace rewind_sense {
inline constexpr double period=360./(48.*2.),lead_per_deg=7.62/360.;
struct Fit {double ratio=0.,reduction=0.,rms=0.,runner=0.;int count=0;};
struct Estimate {
    int mode=0; // 0 not reversing, 1 coherent drive, 2 unobservable
    double arc=0.,angle=0.,unc=0.,z=0.,zu=0.;
    Fit all{},left{},right{};
};
struct History {
    std::vector<double> phi,effort;
    void sample(double roll_deg,double torque_nm){phi.push_back(roll_deg);effort.push_back(torque_nm);}
    Fit fit(double lo,double hi,double rho_min) const{
        Fit out{};
        std::vector<double> x,y;std::vector<int> indices;
        for(size_t i=0;i<phi.size();++i){
            double w=phi[i]-phi.front();
            if(w>=lo-1e-8 && w<=hi+1e-8){x.push_back(w);y.push_back(effort[i]);indices.push_back(int(i));}
        }
        int n=int(x.size());out.count=n;
        if(n<12||hi-lo<2.*period-1e-8)return out;
        // Project out the constant, linear and quadratic time terms. They absorb
        // quasistatic cable loads and the slow bias of the drive.
        std::array<std::vector<double>,3> Q;
        auto inner=[&](const auto& a,const auto& b){double v=0.;for(int j=0;j<n;++j)v+=a[j]*b[j];return v;};
        auto remove=[&](auto& v,int k){
            for(int i=0;i<k;i++){
                double a=inner(v,Q[i]);for(int j=0;j<n;++j)v[j]-=Q[i][j]*a;
            }
        };
        for(int k=0;k<3;++k){
            for(int j=0;j<n;++j){
                double u=(indices[j]-indices[0])/double(indices.back()-indices.front())-.5;
                Q[k].push_back(k==0?1.:(k==1?u:u*u));
            }
            remove(Q[k],k);
            double norm=std::sqrt(inner(Q[k],Q[k]));if(norm<1.e-9)return out;
            for(double& z:Q[k])z/=norm;
        }
        remove(y,3);
        double vv=inner(y,y);if(vv<1e-14)return out;
        // Fixed coarse-to-fine angular grid. Bound the assumed mean transfer
        // ratio in the steady arc. Start and end teeth are not fitted.
        std::vector<double> a(n),b(n);
        auto score=[&](double rho){
            for(int j=0;j<n;++j){
                double phase=6.2831853071795864769*rho*x[j]/period;
                a[j]=std::cos(phase);b[j]=std::sin(phase);
            }
            remove(a,3);remove(b,3);
            double aa=inner(a,a),bb=inner(b,b),ab=inner(a,b),ay=inner(a,y),by=inner(b,y);
            double den=(aa*bb-ab*ab)*vv;
            return den<1.e-15?0.:std::clamp((bb*ay*ay+aa*by*by-2.*ab*ay*by)/den,0.,1.);
        };
        std::vector<std::array<double,2>> tested;
        for(int k=1;k<=100;++k){
            double r=.01*k;if(r+1.e-9<rho_min)continue;
            double v=score(r);tested.push_back({r,v});
            if(v>out.reduction){out.reduction=v;out.ratio=r;}
        }
        const double center=out.ratio;
        for(int k=-9;k<=9;++k){
            double r=center+.001*k;if(r<rho_min||r>1.)continue;
            double v=score(r);if(v>out.reduction){out.reduction=v;out.ratio=r;}
        }
        for(auto q:tested)if(std::abs(q[0]-out.ratio)*(hi-lo)>=period)
            out.runner=std::max(out.runner,q[1]);
        out.rms=std::sqrt(vv*out.reduction/n);
        return out;
    }
    Estimate resolve(double wrist_feed_mm,double noise_nm,double quant_mm) const{
        Estimate e{};e.mode=2;
        if(phi.size()<2)return e;
        const double w=e.arc=std::max(0.,phi.back()-phi.front());
        e.unc=w;
        const double lo=period,hi=w-period;
        if(hi-lo>=4.*period){
            const double least=4.*period/(hi-lo);
            e.all=fit(lo,hi,least);
            e.left=fit(lo,.5*(lo+hi),least);e.right=fit(.5*(lo+hi),hi,least);
            // At least four periods, coherent in the two independent angular
            // halves. Competing frequencies one full cycle away must be weaker.
            bool strong=e.all.rms>=3.*noise_nm && e.all.reduction>2.*e.all.runner;
            bool agreement=e.left.rms>=2.*noise_nm&&e.right.rms>=2.*noise_nm&&
                std::abs(e.left.ratio-e.right.ratio)*(hi-lo)*.5<=period*.5;
            if(strong&&agreement&&e.all.ratio>least+.001){
                e.mode=1;e.angle=-e.all.ratio*w;
                e.unc=period+.5*w*std::abs(e.left.ratio-e.right.ratio);
            }
        }
        // The reverse action can unload a flank and traverse the axial float.
        // Never infer body extraction from rotation alone. A non-positive
        // scheduling offset is bounded by measured retreat and by the pitch.
        e.z=e.mode==1?std::clamp(wrist_feed_mm,e.angle*lead_per_deg,0.):0.;
        // Unresolved location in a nominal 1 mm axial float plus one encoder step.
        e.zu=std::hypot(std::hypot(.5,quant_mm),lead_per_deg*e.unc);
        return e;
    }
};
}
