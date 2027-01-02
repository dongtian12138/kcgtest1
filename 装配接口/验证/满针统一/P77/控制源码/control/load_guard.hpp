// Regulate grip and stored closure. All pressure readouts are estimates.
// The independent contact ledger is written by the plant only.
#pragma once
#include "wrench.hpp"
namespace tripod {
inline thread_local bool flat_finish=false;
inline thread_local bool braced=false;
inline thread_local double probe_pressure=0.;
inline thread_local bool fresh_proof=false;
inline thread_local bool recontact=false;
inline thread_local double reference_torque=0.,bridge_uncertainty=0.;
inline double working_flank(){
    static const double h=.5*1.84*3.141592653589793/180.;
    static const double beta=std::atan2(.355-24.*(1.-std::cos(h)),24.*std::sin(h));
    return beta;
}
inline constexpr double holding_radial=.55/(.003*mu*radius);
struct Supervisor {
    Estimate model{};
    V previous_z{},advance_z{};
    V anchor{},adjust{},stop_goal{},stiff{120.,120.,120.},gap{},request{};
    double anchored=0.,loaded=0.,active=0.,cause=0.,last_index=-1.,quiet=0.,loss=0.,high=0.,isolated=0.,reset=0.;
    double base=0.,off_crown=0.,events=0.,declared=0.,peak=0.,last_rim=0.,retrying=0.;
    // Recovery belongs to the open-hand sequence, not to the load estimator.
    bool reconfigure(double height){
        bool repeated=retrying&&std::abs(height-last_rim)<=.35;
        last_rim=height;retrying=1.;off_crown=1.;
        return repeated;
    }
    Output update(const Sample& x){
        auto& e=model;
        const auto i=x.index;
        const bool first=last_index!=i;
        const auto travel=sub(x.old,x.q);
        // The settled grip continues into the loaded probe. Keep the
        // 45 ms lag matched to bridge history across that boundary.
        const bool continued=(x.mode==5. && x.proof==1. && last_index>=0.);
        gap=first&&!continued?travel:lowpass(gap,travel,.045);
        e.measure(x,gap);
        // Match the response times of measured axial and radial
        // components only during the loaded probe. Reset at entry.
        // No prediction reads past the current control packet.
        if(first){previous_z=e.axial;advance_z={};}
        const bool probing=x.mode==5 && x.proof==1. && x.age<=2.5;
        if(probing){
            advance_z=lowpass(advance_z,scale((.045-.009)/dt,sub(e.axial,previous_z)),.009);
            previous_z=e.axial;
        }
        const bool turn=x.mode==6;
        const bool closing=x.mode==4;
        const bool opening=x.mode==2;
        if(closing&&first&&!active){
            high=loss=isolated=quiet=loaded=0.;peak=0.;
            cause=0.;declared=0.;
        }
        last_index=i;
        V action=x.planned;
        double event=0.,share=0.;
        const auto& b=x.slow;
        if(e.seen){
            if(min3(b)>.5)loaded=1.;
            const bool balanced=loaded&&min3(b)>.5;
            if(closing&&first&&!anchored){anchor=e.free_xy;anchored=1.;}
            if(closing&&balanced&&x.age>1.25){
                // A bounded fit of the same position servo from a slow grasp.
                // Frozen during motion. It is not a torque measurement.
                for(int k=0;k<3;k++){
                    const double stored=x.old[k]-x.q[k];
                    const double Q=.163*e.normal[k]-.076*e.axial[k];
                    if(stored>.012&&Q>1.&&Q<cap-.10){
                        const double obs=std::clamp(Q/stored,96.,144.);
                        stiff[k]+=(obs-stiff[k])*dt/(.25+dt);
                    }
                }
            }
            if(closing&&balanced&&x.age>1.4){
                // Limited observer correction, referenced to the SAME axis
                // through all regrips. Retain the estimate when a pad unloads.
                for(int k=0;k<2;k++)adjust[k]+=dt/(.35+dt)*(bound(e.approach[k]-anchor[k],1.5)-adjust[k]);
            }
            double common=avg(e.total);
            const double worst=max3(e.total),hot=max3(e.risk);
            share=common>.5?worst/(3.*common):0.;
            const bool alarm_zone=loaded&&(!opening||x.age<.12);
            if(opening||x.mode==12)loaded=0.;
            high=(alarm_zone&&hot>limit)?high+1.:0.;
            isolated=alarm_zone&&worst>12.&&share>.50?isolated+1.:0.;
            loss=alarm_zone&&(min3(b)<.12&&max3(b)>.6)?loss+1.:0.;
            if(!active&&(x.invalid||high>=4.||loss>=12.||isolated>=12.||
                    (alarm_zone&&hot>limit+4.)||(turn&&norm(e.ecc)>3.0))){
                active=1.;quiet=0.;stop_goal=x.old;events+=1.;declared=x.step;
                cause=x.invalid?1.:high>=4.?2.:loss>=12.?3.:isolated>=12.?4.:hot>limit+4.?5.:6.;
                event=cause;
            }
            // A confirmed quiet hand, verified again in the open window, is
            // the only route back into the grasp. No blind re-arm on timeout.
            if(active){
                const double residual=norm(sub(x.old,x.q));
                const bool clear=max3(b)<.13 && min3(b)>-.13 && residual<.004;
                quiet=clear?quiet+1.:0.;
                if(x.reference&&quiet>=20.&&!x.invalid){
                    active=0.;loaded=0.;reset=x.step;event=-1.;
                    high=isolated=loss=0.;
                }else{
                    for(int k=0;k<3;k++){
                        const double off=k==1?.095:0.;
                        // Bleed the stored displacement simultaneously.
                        // The more heavily loaded channel is opened faster.
                        const double v=std::clamp(.12+std::max(0.,e.risk[k])*.009,.12,.55);
                        // The command may have reached the nominal opening while
                        // the encoder still records a smaller aperture. Allow one
                        // full Hall interval, then back out the measured deficit.
                        // Remain inside the regular full-open target. The existing
                        // monotonic limiter prevents re-squeezing on recovery.
                        const double lag=std::max(0.,x.q[k]-x.old[k]-tick);
                        const double target=std::max(.59-off,
                             std::min(.623-off,stop_goal[k]-.012)-lag);
                        double next=std::min(x.old[k],std::max(target,x.old[k]-dt*v));
                        if(opening)next=std::min(next,x.planned[k]);
                        action[k]=next;
                    }
                }
            }else if(x.mode==0. && x.close && x.late){
                // The wrist drive is paused. Remove a common fraction
                // of the stored closure in advance of the lighter proof.
                // Preserve the relative share rather than closing a weak pad.
                const double proof=.55/(3.*mu*radius*.001);
                const double ratio=std::clamp((avg(e.normal)-proof)/std::max(1.,avg(e.normal)),0.,.5);
                for(int k=0;k<3;k++){
                    const double v=std::min(.070,ratio*std::max(0.,x.old[k]-x.q[k])/.095);
                    action[k]=x.old[k]-dt*v;
                }
            }else if(x.proof>1.5){
                for(int k=0;k<3;k++){
                    const double target=.627-(k==1?.095:0.);
                    const double speed=.12+.006*std::max(0.,e.risk[k]);
                    action[k]=std::min(x.old[k],std::max(target,x.old[k]-dt*speed));
                }
                loaded=0.;
            }else if(opening){
                // A fixed partial-open setpoint must not add squeeze.
                for(int k=0;k<3;k++)action[k]=std::min(x.old[k],x.planned[k]);
            }else if(closing||loaded){
                const double F=std::clamp(e.axial_sum,0.,30.);
                const double T=std::max(std::abs(e.twist),.55);
                // Grip effort from the friction circle, not equal bridge
                // readings. The 0.55 Nm design point is inherited from J.
                // On the chamfer, part of axial support is supplied by
                // the sloping common normal. Charge only the orthogonal
                // component to friction. Use the CAD working angle.
                const double slope=x.late?.29:0.;
                const double axial_residual=std::max(0.,F-3.*22.*slope);
                const double normal_plan=std::hypot(1000.*T/radius,axial_residual)/(3.*mu);
                const double normal_cap=(limit-2.6)/std::hypot(1.,mu);
                double nominal=x.late?std::clamp(normal_plan,21.4,23.1):
                    std::min(normal_cap,std::max(1.12*normal_plan,19.6));
                // After braking use only the holding design moment, not
                // the breakaway demand. Do not wind up the low-side drive
                // to compensate a change in the pressure direction.
                // Keep the same 19.6 N closure reference during this
                // registered side-wall stroke. Keep original relief,
                // reserve and independent supervisor dynamics.
                if(x.proof){
                    // Match the squeeze envelope to the prescribed proof
                    // velocity. Avoid retaining the breakaway effort through
                    // either of the stationary intervals.
                    const double u=std::clamp(x.age/2.25,0.,1.);
                    const double motion=16.*u*u*(1.-u)*(1.-u);
                    const double light=.55/(3.*mu*radius*.001);
                    nominal=flat_finish?light:light+motion*(nominal-light);
                }
                // Preserve the registered radial target until the probe
                // has stopped, then taper it with the same unloading law.
                if(flat_finish && fresh_proof){
                    if(turn){
                        const double beta=working_flank();
                        static const double entry=27.6*std::cos(beta+std::atan(mu));
                        // Follow the load along the nominal normal. At
                        // light loads, allow a pad to find the next flank.
                        const double X=T/(.003*radius*std::tan(beta));
                        // After an overload, use the existing smooth-ring
                        // holding load until measured support returns.
                        nominal=reset>0.?std::clamp(X,holding_radial,19.6):
                                recontact?std::clamp(X,entry,19.6):19.6;
                    }
                    if(x.proof){
                        // Equal tangential effort and RMS of individual
                        // axial reactions. No assumed support by grooves.
                        const double tangential=reference_torque/(3.*radius*.001);
                        const double z2=dot(e.axial,e.axial)/3.;
                        nominal=std::min(normal_cap,std::sqrt(tangential*tangential+z2)/mu+
                                         bridge_uncertainty/.120);
                    }
                }
                if(x.proof && probe_pressure>0.){
                    nominal=std::min(nominal,probe_pressure);
                    if(first)base=nominal;
                }
                if(x.proof&&x.age>2.5){
                    const double u=std::clamp((x.age-2.5)/1.1,0.,1.);
                    // Ensure the thrust can also fall on the rounded crown:
                    // never wind closure back up to compensate for sliding upward.
                    // Do not discard radial grip faster than the measured
                    // axial reaction falls. The moment bias and the thrust
                    // share the same cone on the upper land of the ring.
                    const double pitch_slope=pitch/(2.*3.141592653589793*.020);
                    const double raising=.020*(mu+pitch_slope)/(1.-mu*pitch_slope);
                    const double Mref=.05+raising*std::max(0.,20.-F);
                    const double effort=std::hypot(Mref/(mu*radius*.001),F/(mu+std::tan(.29)));
                    const double keep=std::clamp(effort/3.,3.,nominal);
                    nominal+=(keep-nominal)*u*u*(3.-2.*u);
                }
                if(closing&&first)base=nominal;
                base+=dt/(.09+dt)*(nominal-base);
                const V ec=balanced?e.ecc:V{};
                const double wc=std::min(1.,.95/std::max(.01,norm(ec)));
                for(int k=0;k<3;k++){
                    // A restoring radial stiffness in the two differential
                    // modes. The common mode alone sets squeeze. Correct
                    // for unequal axial and tangential resultant components.
                    const double delta=dot(ec,n[k])*wc;
                    const double other=std::hypot(e.side[k],e.axial[k]);
                    double allowance=(x.late||flat_finish)?26.2:27.6;
                    if(turn && braced && flat_finish){
                        const double flank=working_flank();
                        static const double ratio=std::sin(flank+std::atan(mu));
                        const double duty=1.12*avg(e.side)/ratio;
                        allowance=std::clamp(duty,allowance,27.6);
                    }
                    const double projected=std::sqrt(std::max(0.,allowance*allowance-other*other));
                    const double differential=bound(.55*((e.total[k]-e.normal[k])-(common-avg(e.normal))),1.5);
                    const double normal_goal=std::min({normal_cap,projected,base-1.65*delta-differential});
                    const double sense=(b[k]+.0092*e.axial[k])/(x.late?.120:.118);
                    request[k]=normal_goal;
                    const double approach=closing?.07:.035;
                    const double tau=closing?.063:.095;
                    double v=bound((normal_goal-sense)*.163/(tau*stiff[k]),approach);
                    // A common elastic preload held on three supporting pads.
                    // Relax the stored closure toward the low-speed load
                    // distribution. Do not chase each inferred side force.
                    if(turn && braced){
                        const double z=e.axial_sum/3.;
                        const double gap=(.16282*nominal-.07803*z)/stiff[k];
                        v=bound((gap-(x.old[k]-x.q[k]))/(4.*tau),approach);
                    }
                    if(probing && probe_pressure>0. && v<0.)
                        v=std::max(-.070,(normal_goal-sense)*.163/(tau*stiff[k]));
                    if(x.proof&&x.age>2.5)v=std::min(0.,v);
                    if(x.proof&&x.age<=2.5)v=std::min(v,.018);
                    if(e.risk[k]>allowance)v=std::min(v,-.02*(e.risk[k]-allowance));
                    if(probing){
                        const double z=e.axial[k],q=z+advance_z[k];
                        const double fast3=std::sqrt(std::max(0.,e.risk[k]*e.risk[k]+q*q-z*z));
                        if(fast3>allowance)v=std::min(v,-.02*(fast3-allowance));
                    }
                    // Angle change and soft stop derived from the measured
                    // displacement, with saturation and explicit back-out.
                    const double off=k==1?.095:0.;
                    double stored=std::min(.039,cap/stiff[k]+tick/2.);
                    if(!x.late && turn){
                        // Flat band only. For Q = Jr*R - Jz*Z, the smallest
                        // drive moment at the allowed force is attained on the
                        // axial boundary of the friction cone. Leave half a
                        // Hall interval in reserve. This acts on stored position
                        // error, never on the contact solver.
                        const double Q=(.16282-mu*.07803)*limit/std::hypot(1.,mu);
                        stored=std::min(stored,Q/stiff[k]-tick/2.);
                    }
                    v=std::min(v,(x.q[k]+stored-x.old[k])/dt);
                    action[k]=std::clamp(x.old[k]+dt*std::clamp(v,-.12,approach),.545-off,.724-off);
                }
            }
            peak=std::max(peak,worst);
        }
        return {e.normal,e.side,e.axial,e.total,e.torque,e.risk,e.ecc,action,request,
                active,event,quiet,loaded,e.axial_sum,e.uncertain,share,base};
    }
};
static_assert(std::is_trivially_copyable_v<Supervisor>);
static_assert(sizeof(Sample)==43*sizeof(double));
static_assert(sizeof(Output)==35*sizeof(double));
}
