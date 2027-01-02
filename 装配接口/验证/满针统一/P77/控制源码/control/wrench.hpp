// Load and offset reconstruction from the existing three Hall channels,
// calibrated bending bridges and the original six-axis wrist. No plant API.
// Inputs use mm, rad, N, N mm (wrist) and N m (bridge). Order F3 F2 F1.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <type_traits>
namespace tripod {
using V=std::array<double,3>;
using W=std::array<double,6>;
constexpr double dt=1./240.,pitch=.00762,mu=.45,radius=23.6,limit=30.,gear=240.,cap=.060*gear*.9*.30;
constexpr double tick=3.14159265358979323846/1440.;
inline double bound(double x,double L){return std::clamp(x,-L,L);}
inline double max3(const V& x){return *std::max_element(x.begin(),x.end());}
inline double min3(const V& x){return *std::min_element(x.begin(),x.end());}
inline double avg(const V& x){return (x[0]+x[1]+x[2])/3.;}
inline double dot(V a,V b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
inline double norm(V a){return std::sqrt(dot(a,a));}
inline V sum(V a,V b){for(int i=0;i<3;i++)a[i]+=b[i];return a;}
inline V scale(double g,V a){for(double& x:a)x*=g;return a;}
inline V sub(V a,V b){return sum(a,scale(-1.,b));}
inline V cross(V a,V b){return {a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]};}
inline V xyz(W x){return {x[0],x[1],x[2]};}
inline V rot(W x){return {x[3],x[4],x[5]};}
inline V apply(V axis,V x,bool back=false){
    for(int i=0;i<3;i++){
        const int k=back?i:2-i,a=(k+1)%3,b=(k+2)%3;
        double s=std::sin(axis[k])*(back?-1.:1.),c=std::cos(axis[k]);
        double u=x[a]*c-x[b]*s; x[b]=x[a]*s+x[b]*c;x[a]=u;
    }
    return x;
}
inline V lowpass(V x,V y,double t){return sum(x,scale(dt/(dt+t),sub(y,x)));}
constexpr V zhat={0.,0.,1.};
constexpr double co=.86602540378443864676;
// Pad normals at the nominal 60-degree palm command.
constexpr V n[]={{co,-.5,0.},{-co,-.5,0.},{0.,1.,0.}};
constexpr V t[]={{.5,co,0.},{.5,-co,0.},{-1.,0.,0.}};
// At q+.095*[0,1,0] = .655 rad in the hand frame. See CAD derivation.
constexpr V radius0={23.589163,23.072624,23.589163};
constexpr V flexK={1840.58246,1062.66549,1840.53945};
constexpr V gainM={.000858086,.000860927,.000858085};
constexpr V gainR={.01844879,.01807950,.01844889};
constexpr V gainZ={.02016875,.02023494,.02016834};
constexpr V A={57.754698,57.238158,57.754696};
constexpr double palmZ=158.63714;
// 12-bit readback calibration, in the three native ADC channels. An
// upper rail is censored, so that reading cannot certify a safe load.
inline bool saturated(V digital){
    constexpr V scale={.0010894,.00088025,.0010896};
    constexpr V offset={-.75505,-.10995,-.69025};
    for(int i=0;i<3;i++)if(digital[i]>=offset[i]+4094.5*scale[i])return true;
    return false;
}
struct Sample {
    double step,index,mode,age,frame,reference,proof,close,late,invalid;
    V q,B,slow,old,planned;
    W arm,load,correction;
};
struct Output {
    V radial,side,axial,result,moment,risk,offset,act,request;
    double guard,event,quiet,held,bias,uncertain,share,base;
};
struct Estimate {
    W rest{},collector{};
    V fast{},smooth{},ecc{},point{},normal{},side{},axial{},total{},torque{},risk{},approach{},free_xy{};
    double samples=0.,seen=0.,uncertain=0.,axial_sum=0.,twist=0.;
    void measure(const Sample& x,const V& gap) {
        const auto b=x.B;
        if(x.reference>0.){
            ++samples;
            for(int k=0;k<6;k++) collector[k]+=(x.load[k]-collector[k])/samples;
        }else if(samples>0.){
            // Admit a zero update only with unloaded position and bridge evidence.
            if(!seen || (max3(x.slow)<.13 && min3(x.slow)>-.13 && norm(sub(x.q,x.old))<.0038))
                rest=collector;
            samples=0.;collector={};seen=1.;
        }
        if(!seen)return;
        fast=lowpass(fast,b,.009);
        smooth=lowpass(smooth,b,.045);
        auto frame=[&](V u){return apply(rot(x.correction),apply(rot(x.arm),u,true));};
        auto unframe=[&](V u){return apply(rot(x.arm),apply(rot(x.correction),u,true));};
        // Translate from the estimated face to the empty hand reference.
        const V F=frame(sub(xyz(x.load),xyz(rest)));
        V M=sum(frame(sub(rot(x.load),rot(rest))),cross(xyz(x.correction),F));
        const V tcp=sub(xyz(x.arm),unframe(xyz(x.correction)));
        V planes{},shift{};
        for(int i=0;i<3;i++){
            // The active Hall angle excludes the elastic carrier flexion.
            // The 0.858 and 0.861 factors refer bridge units to bending.
            const double dq=x.q[i]+(i==1?.095:0.)-.655;
            const double flex=std::max(0.,smooth[i])/(1000.*gainM[i]*flexK[i]);
            planes[i]=radius-radius0[i]+162.8*dq-137.5*flex;
            shift=sum(shift,scale(2./3.*planes[i],n[i]));
        }
        // Reject common changes in aperture (unknown nut phase, contact height).
        // During an opening the last centre estimate is not updated.
        const bool three=min3(smooth)>.45&&min3(x.slow)>.45;
        if(three)ecc=lowpass(ecc,shift,.060);
        else if(x.mode==4||x.reference) ecc=lowpass(ecc,{},.020);
        free_xy=tcp;
        point=unframe(ecc);point[2]=0.;
        approach=sub(tcp,point);
        // M at the inferred grasp plane. Bending yields the axial
        // distribution first, so common thrust does not masquerade as grip.
        const double H=x.late?39.9:42.6;
        const V e=scale(std::min(1.,3./std::max(.01,norm(ecc))),ecc);
        M=sum(M,cross(sub(e,scale(H,zhat)),F));
        axial_sum=F[2];twist=M[2]*.001;
        V planar={F[0],F[1],0.};
        uncertain=three?0.:1.;
        // Virtual work provides a second estimate for the two *differences*
        // in support. Common closure stiffness is a nuisance parameter:
        //   B_i = kr_i R_i + kz_i Z_i
        //   K g_i = Jr_i R_i - Jz_i Z_i (low-speed servo approximation)
        // Eliminate R_i, solve for K with sum Z_i = Fz. No commanded
        // position is interpreted as a measured current or measured torque.
        V kr{},kz{},rhs{},den{},ZW{},ZQ{};
        const double Jr=.16282+.002*(42.6-H);
        const double Jz=.07803;
        double cover=0.,stiffness=0.;
        for(int i=0;i<3;i++){
            kr[i]=gainR[i]+gainM[i]*(palmZ-H);
            kz[i]=gainZ[i]-gainM[i]*(A[i]-radius+dot(e,n[i]));
            ZW[i]=F[2]/3.-2.*dot(t[i],M)/(3.*radius);
            rhs[i]=Jr*smooth[i]/kr[i];
            den[i]=Jz+Jr*kz[i]/kr[i];
            stiffness+=rhs[i]/den[i];cover+=gap[i]/den[i];
        }
        const double fit=cover>.1?(stiffness-F[2])/cover:0.;
        const double K=std::clamp(fit,96.,144.);
        bool observed=three&&min3(gap)>2.*tick&&std::abs(fit-K)<18.;
        for(int i=0;i<3;i++){
            // A clipped drive or a fast elastic transient contributes
            // less information than a resolved, settled position error.
            ZQ[i]=(rhs[i]-std::min(cap,K*gap[i]))/den[i];
        }
        const double common=avg(ZQ);
        for(int i=0;i<3;i++){
            const double prior=ZQ[i]-common+F[2]/3.;
            const double diff=ZW[i]-prior;
            const double width=3.*std::hypot(K*tick/std::sqrt(12.),Jr*.030/kr[i])/den[i];
            // Robust fusion: reject a large *disagreement*, not a
            // large individual axial load confirmed by both channels.
            const double correction=diff/std::sqrt(1.+(diff/width)*(diff/width));
            if(observed)axial[i]=prior+.5*correction;
            else axial[i]=ZW[i];
            if(!observed||std::abs(diff)>2.*width)uncertain=1.;
        }
        const double residual=F[2]/3.-avg(axial);
        for(int i=0;i<3;i++){
            axial[i]+=residual;
            normal[i]=std::max(0.,(smooth[i]-kz[i]*axial[i])/kr[i]);
            planar=sub(planar,scale(normal[i],n[i]));
        }
        for(int i=0;i<3;i++){
            const double X=normal[i],Z=axial[i];
            const double Y=M[2]/(3.*radius)+2.*dot(t[i],planar)/3.;
            // Tangential reaction includes facet geometry. No exact split
            // between bonded, slipping and normal tractions is assumed.
            side[i]=Y;torque[i]=Y*radius*.001;
            total[i]=std::sqrt(X*X+Y*Y+Z*Z);
            const double lead=(fast[i]-smooth[i])/.118;
            const double near=std::max(0.,X+lead);
            risk[i]=std::sqrt(near*near+Y*Y+Z*Z);
        }
    }
};
}
