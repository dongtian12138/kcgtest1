// Axial registration against the outer lip with the existing fingertips.
// All measurements are in the hand frame. Calibration is a nominal forward
// map, independent of the contact solver, ring orientation and nut depth.
#pragma once
#include "wrench.hpp"
namespace tripod {
constexpr double hover=13.5, barrel=24.6, crown=20.1;
inline double ramp(double f){
    f=std::clamp(f,0.,1.); return f*f*f*(10.+f*(6.*f-15.));
}
struct Rim {
    // Profile distance from the nominal TCP to the nut datum at an
    // effective Hall aperture. F2 has a 0.517 mm smaller root radius.
    static double datum(double a){
        constexpr double height[]={19.82,19.26,18.85,18.51,18.23,17.98,17.77,17.58,17.44,17.30,17.17};
        const double u=std::clamp((a-.659)*1000.,0.,10.);
        int k=std::min(9,int(u));
        return height[k]+(height[k+1]-height[k])*(u-k);
    }
    // Persistent registers. Feed is evaluated under the same small load
    // even when the subsequent squeeze is to be applied to a different band.
    double count=0.,origin=0.,last=0.,estimate=0.,initial=0.,advance=0.,increment=0.,stalled=0.;
    double high=0.,bearing=0.,chosen=barrel,reject=0.;
    // Per attempt registers.
    double timing=0.,phase=0.,goal=0.,sumz=0.,samples=0.,quality=0.,dispersal=0.;
    double minB=0.,travel=0.,depth=0.,outward=0.,jump=0.,in_contact=0.,maxpress=0.;
    V old{},cmd{},cumulative{};
    constexpr static V spread{.667,.5688,.667};
    constexpr static V free{.606,.511,.606};
    void begin(double z,V digits){
        phase=0.;timing=0.;initial=goal=z;old=digits;cmd=digits;
        sumz=samples=quality=dispersal=minB=travel=depth=outward=jump=in_contact=maxpress=reject=0.;
        cumulative={};
    }
    void next(int state,double now){
        phase=state;timing=now;old=cmd;outward=goal;
    }
    // Contact primitive. Only its delivered encoder, effort and flexion
    // readbacks are sampled. Wrist targets are integrated at the motion rate.
    bool sample(double dt0,double now,double z,const V& q,const V& bend,
                const V& live,double pressure,bool delivered){
        const double s=now-timing;
        maxpress=std::max(maxpress,pressure);
        if((phase==0||phase==1) && (max3(bend)>1.30||pressure>10.||max3(live)>1.75)){
            reject=1.;next(2,now);return false;
        }
        if(phase==0){
            const double r=ramp(s/1.15);
            if(delivered) cmd=sum(old,scale(r,sub(spread,old)));
            if(s>1.3&&delivered)next(1,now);
        }else if(phase==1){
            constexpr double target=3.5;
            const double rate=std::clamp(.75*(target-pressure)+goal-z,-1.5,2.);
            goal=std::max(initial-9.,goal-dt0*rate);travel=initial-z;
            if(delivered){
                if(pressure>1.||max3(bend)>.14)in_contact+=dt;
                // Differential radial compliance, preserving the nominal
                // aperture. Allow the last pad to reach the same shoulder.
                if(in_contact>0.){
                    for(int k=0;k<3;k++){
                        const double v=bound((avg(bend)-bend[k])/.118*.163/(120.*.18),.025);
                        cmd[k]=spread[k]+bound(cmd[k]+v*dt-spread[k],.007);
                    }
                }
                if(in_contact>.30&&pressure>1.5&&pressure<6.5&&avg(bend)>.030){
                    V lines{};
                    for(int k=0;k<3;k++){
                        const double reduction=137.5*std::max(0.,bend[k])/(162.8*1000.*gainM[k]*flexK[k]);
                        lines[k]=datum(q[k]+(k==1?.0982:0.)-reduction);
                    }
                    const double h=z+avg(lines);
                    sumz+=h;++samples;
                    cumulative=sum(cumulative,lines);
                    minB+=min3(bend);quality+=pressure;
                    dispersal+=max3(lines)-min3(lines);
                }
                if(samples>=60.){
                    depth=sumz/samples;
                    jump=count?last-depth:0.;
                    minB/=samples;quality/=samples;dispersal/=samples;
                    if(!count)origin=depth;
                    if(count && std::abs(jump)>3.)reject=2.;
                    if(!reject){
                        increment=jump;
                        if(count)stalled=(increment<.35)?stalled+1.:0.;
                        ++count;last=depth;
                        estimate=count<=1?depth:.80*depth+.20*(estimate-std::clamp(increment,-.5,1.25));
                        advance=origin-estimate;
                        bearing=(advance>1.90);
                        // Nominal travel of the body from handoff. One
                        // full millimetre of axial float is possible, so
                        // use the shorter path only when travel has stalled.
                        constexpr double line=14.605-7.85;
                        high=(advance>=line||(bearing&&advance>line-1.&&stalled>=1.));
                        chosen=high?crown:barrel;
                    }
                    next(2,now);
                }else if(s>=5.6){
                    reject=3.;next(2,now);
                }
            }
        }else if(phase==2){
            if(delivered)cmd=sum(old,scale(ramp(s/.7),sub(free,old)));
            if(s>.85&&delivered){
                if(reject)return true;
                next(3,now);
            }
        }else if(phase==3){
            goal=outward+ramp(s/2.25)*(estimate-chosen-outward);
            if(s>=2.75&&delivered){phase=4.;return true;}
        }
        return false;
    }
};
}
