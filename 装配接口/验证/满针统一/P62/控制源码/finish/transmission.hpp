// One source for simulation and digital-only replay. No simulator imports.
#pragma once
#include "../control/grip_bridge.hpp"
#include "observer.hpp"
namespace transfer_j {
using namespace flexion;
constexpr double stroke=360./96.,lead_step=7.62/96.,move_s=2.25,duration=move_s+.25;
constexpr int length=600;
constexpr double t=.00762/(2.*3.141592653589793*.020);
constexpr double reverse_arm=20.*(.45-t)/(1.+.45*t);
struct Window {
    int n=0;
    double f=0.,m=0.,q=0.,maxerr=0.;
    Tri B{},ab{};
    void add(double a,double z,double phi,const Tri& b,double err=0.){
        ++n;f+=(a-f)/n;m+=(z-m)/n;q+=(phi-q)/n;
        maxerr=std::max(maxerr,err);
        for(int i=0;i<3;i++){
            B[i]+=(b[i]-B[i])/n;ab[i]+=(std::abs(b[i])-ab[i])/n;
        }
    }
};
struct Handoff {
    int station=-1;
    bool armed=false,passed=false;
    Window early{},late{};
    void reset(){early={};late={};}
};
struct Readback {
    int n=0;
    std::array<double,24> f{},m{};
    double axial=0.,torque=0.;
    void add(double z,double a){
        int i=n++%24;
        axial+=(z-f[i])/24.;torque+=(a-m[i])/24.;
        f[i]=z;m[i]=a;
    }
};
struct Evidence {
    bool observable=false,transfer=false,quiet=false,stable=false,positive=false,accepted=false,pause=false;
    double lever=0.,spread=0.,excess=0.;
};
struct Challenge {
    bool active=false,violation=false;
    double target=0.,room=0.,travel=0.,start=0.,prev=0.,prev_m=0.,work=0.;
    int n=0;
    Window moving{},settled{};
    void begin(bool ready,double sector,double allowance,double f,double bias,double minimum){
        *this=Challenge{};
        room=std::min(allowance,std::max(0.,sector));
        // Only the fixed excitation is required a priori. The remaining
        // sector bounds the adaptive unload; actual low-load feedback
        // and measured response still determine eligibility.
        active=ready&&room+1.e-9>=stroke;
        target=std::clamp(f+bias,minimum,assist());
    }
    double command(double seconds)const{
        const double s=std::clamp(seconds/move_s,0.,1.);
        return stroke*s*s*s*(10.+s*(-15.+6.*s));
    }
    void observe(double f,double m,double phi,const Tri& b){
        if(!active||n>=length)return;
        if(!n)start=phi;
        else work+=.5*(m+prev_m)*(prev-phi)/across::to_deg;
        prev=phi;prev_m=m;
        if(n>=180&&n<360)moving.add(f,m,phi,b);
        if(n>=length-24)settled.add(f,m,phi,b);
        ++n;
    }
    Evidence measure(double sf,double sm,double band)const{
        Evidence u;
        u.observable=active&&!violation&&n==length&&moving.n==180&&settled.n==24&&
             std::abs(travel-stroke)<1.e-7&&start-settled.q>=.2-1.e-7&&
             work>3.*sm*stroke/across::to_deg&&moving.m>3.*sm&&moving.f>3.*sf&&settled.f>3.*sf&&
             std::min(low(moving.B),low(settled.B))>band;
        if(!u.observable)return u;
        // Equivalent return lever in mm. A signed response, never a load
        // readout. A lower-confidence crossing of the nominal screw
        // backdrive scale is a falsifiable hypothesis, not a guarantee.
        u.lever=-1000.*settled.m/settled.f;
        u.spread=3.*(1000.*sm+std::abs(u.lever)*sf)/(settled.f-3.*sf);
        u.excess=u.lever-u.spread-reverse_arm;
        u.positive=u.excess>0.;
        return u;
    }
};
struct Test {
    bool enabled=false;
    Readback high{},unloaded{};
    Challenge challenge{};
    Window opened{};
    int opening=0;
    std::array<Tri,24> last{};
    Tri relief{};
    void begin(bool candidate){*this=Test{};enabled=candidate;}
    void sample(int phase,double f,double m,double phi,const Tri& bend){
        if(phase==0)high.add(f,m);
        if(phase==2){
            int k=unloaded.n%24;
            for(int i=0;i<3;i++)relief[i]+=(bend[i]-last[k][i])/24.;
            last[k]=bend;unloaded.add(f,m);
        }
        if(phase==3&&opening<120){
            if(opening>=36&&opening<72)opened.add(f,m,phi,bend);
            ++opening;
        }
    }
    bool ready(double sf,double sm,double limit,double band)const{
        return high.n>=24&&unloaded.n>=24&&low(relief)>band&&
          high.axial-unloaded.axial>3.*std::sqrt(2.)*sf&&
          std::abs(unloaded.axial)+3.*sf<limit&&unloaded.torque>3.*sm;
    }
    Evidence forecast(double sf,double sm,double limit,double band)const{
        auto r=challenge.measure(sf,sm,band);
        r.transfer=ready(sf,sm,limit,band)&&challenge.settled.f>limit+3.*sf&&
                   opening==120&&opened.n==36&&low(opened.B)>band;
        return r;
    }
    Evidence decide(Evidence r,const Handoff& h,const Channel& bridge,double sf,double sm)const{
        const auto& a=h.early;const auto& b=h.late;
        // Verify disappearance of the finger load and actuator travel.
        // Two moving averages guard against a single zero crossing.
        r.quiet=b.n>=59&&b.maxerr<=.002&&top(b.ab)<bridge.band()&&
            // Compare two different open-hand measurements, each with
            // the same repeatability floor and a possible code error.
            std::abs(b.f)<=3.*std::hypot(sf,sf)+.05&&
            std::abs(b.m)<=3.*std::hypot(sm,sm)+.0005;
        r.stable=a.n>=59&&a.maxerr<=.002&&top(a.ab)<bridge.band()&&
            std::abs(b.f-a.f)<=3.*std::sqrt(2.)*sf&&std::abs(b.m-a.m)<=3.*std::sqrt(2.)*sm;
        r.accepted=h.armed&&r.observable&&r.positive&&r.transfer&&r.stable&&r.quiet&&!bridge.bad;
        r.pause=(r.positive&&!r.accepted)||challenge.violation||bridge.bad;
        return r;
    }
};
} // namespace transfer_j
