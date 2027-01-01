// E: qualify loss of angular motion using *two* distinct observations:
// short take-up under working load, then transmission after external thrust
// is removed. A permitted release is a prediction. No ground truth enters.
#pragma once
#include "observer.hpp"
#include "transfer.hpp"
#include <limits>
namespace across {
using seat_proof::Window;
struct Bearing {
    // Open-hand stationary interval immediately before this grasp.
    Window rest{};
    int loaded_grips=0;
    bool repeat=false,was_low=false,excess=false,opened=false;
    double prior_turn=0.;
    bool unresolved_pair(double next)const{
        // The two staggered half-rows together span 7.5 degrees. A small
        // prediction on one grasp cannot cancel positive travel on the other.
        return prior_turn+next<=2.*tooth+1.e-9;
    }
    int references=0;
    double maximum=0.,run_sigma=.005,digit_error=0.;
    void learn(double measured){
        if(measured>maximum){maximum=measured;run_sigma=sm;}
        ++references;
    }
    double margin(double measured)const{
        return measured-maximum-3.*std::hypot(run_sigma,sm);
    }
    double ref_f=0.,ref_m=0.,sf=0.,sm=0.;
    void commit(){
        if(rest.n<20)throw std::runtime_error("short unloaded reference");
        ref_f=rest.force;ref_m=rest.torque;
        sf=std::max(.05,rest.noise_F());sm=std::max(.005,rest.noise_M());
        opened=digit_error<=.002;digit_error=0.;rest={};
    }
};
struct LoadCurve {
    // Axial and torsional responses need not rise at the same instant.
    // Position the onset of resistance in encoder-angle space. Require the
    // two loads to coexist later at the working scale of the low-thrust pass.
    static constexpr int history=14; // 45 ms filter memory + one 100 Hz period
    std::array<double,history> travel{};
    int packets=0,consecutive=0,dominant=0,torsion=0;
    // A transient pawl peak is not a proof of a hard stop. Compare the
    // 100 ms mean with the largest same-window running torque of this joint.
    std::array<double,24> buffer{};
    double sum=0.,maximum=0.;
    double onset=-1.,earliest=-1.,requested=0.,first=0.,strength=-1.,early_retreat=0.,z0=0.;
    void observe(Packet p,const Bearing& r,double rise,double axial,double dwell){
        if(!packets){first=p.roll;z0=p.z;}
        const double a=first-p.roll;
        auto& slot=buffer[packets%24];sum-=slot;slot=p.moment-r.ref_m;sum+=slot;
        if(packets>=23)maximum=std::max(maximum,sum/24.);
        if(a<=tooth+1.e-9)early_retreat=std::max(early_retreat,p.z-z0);
        const double low=travel[packets%history];
        travel[packets%history]=a;++packets;
        if(p.moment-r.ref_m>=rise){
            if(!torsion){earliest=std::max(0.,low);requested=a;}
            ++torsion;
            if(onset<0.&&torsion>=int(std::ceil(240.*dwell))){
                onset=std::max(0.,requested);strength=earliest;
            }
            consecutive=(p.force-r.ref_f>=axial)?consecutive+1:0;
            dominant=std::max(dominant,consecutive);
        }else {torsion=0;consecutive=0;}
    }
    bool supported(double dwell)const{
        return onset>=0.&&dominant>=int(std::ceil(240.*dwell));
    }
    bool local()const{return onset>=0.&&strength<=tooth+1.e-8;}
};
struct Evidence {
    Packet p{};
    void from(const Window& w){p={w.z,w.roll,w.force,w.torque};}
};
struct Proof {
    bool active=false,ran=false;
    int start_step=-1,end_step=-1,decision=0,candidate=0,total=0;
    double clock=0.,pulse=0.,level=0.,peak=0.,remain=0.,motion=0.,best_against=0.;
    Packet initial{};
    Evidence loose{},recovered{},after{};
    std::array<double,3> grip{};
    seat_proof::Cycle test{};
    double min_gap=1.,sF=0.,sM=0.,reaction=0.,response=0.,slide=0.;
    double raw_slide=0.,target_slide=0.,target_early=0.,target_late=0.;
    int touches=0;
    // The entry is deliberately only a hypothesis. The D controller's
    // kinematic observer is kept intact and can veto a moving nut.
    bool begin(int step,double dt,const double* r,const double* unload,
               double rot,const Packet& p,const std::array<double,6>& goal,
               const std::array<double,3>& fingers,const Bearing& zero,bool challenge=false){
        start_step=step;initial=p;grip=fingers;
        if(!unload||r[2]-rot<tooth){decision=-1;start_step=-1;return false;}
        test.begin(goal,zero.ref_f,zero.ref_m,r[2]-rot,rot);
        test.challenge=challenge;
        test.hold=unload[7]*.001;test.rise=r[7]*.001;
        test.gain_z=unload[3];test.max_vz=unload[4];test.max_out=unload[5];test.max_rate=unload[9];
        sF=zero.sf;sM=zero.sm;test.force_band=std::max(6.*sF,.50);
        clock=test.span;total=int(std::lround(clock/dt));
        best_against=0.;active=ran=true;return true;
    }
    bool update(int step,double dt,bool fresh,const Packet& p,
                std::array<double,6>& goal,const std::array<double,3>& enc,
                double& rotation){
        pulse=test.drive(dt,p.force,p.moment,goal,p.z,p.roll);
        rotation=test.arc+pulse;
        if(fresh){
            const int n0=test.rest.n,n1=test.last.n;
            test.sample(dt,p.force,p.moment,p.z,p.roll);
            if(test.rest.n>n0)target_early+=(goal[5]*to_deg-target_early)/test.rest.n;
            if(test.last.n>n1)target_late+=(goal[5]*to_deg-target_late)/test.last.n;
            for(int k=0;k<3;k++)min_gap=std::min(min_gap,grip[k]-enc[k]);
            reaction=p.moment-test.bias_m;
            if(reaction>=.5*test.rise)++touches;else touches=0;
            best_against=std::max(best_against,touches/240.);
        }
        if(test.return_time==0.||test.step<std::lround((test.return_time+test.tail)/dt))return false;
        active=false;end_step=step;clock=test.step*dt;
        if(test.free.n<35||test.driven.n<40||test.last.n<35||test.rest.n<35)
            throw std::runtime_error("missing support windows");
        loose.from(test.light);recovered.from(test.driven);after.from(test.last);peak=test.peak;
        remain=test.rest.z-test.last.z;motion=test.free.roll-test.last.roll;
        // A measured reduction followed by a recovery is needed. An
        // unchanged torque is not evidence, even if its value is high.
        response=std::min({test.free.torque,test.driven.torque,test.last.torque})-test.light.torque;
        raw_slide=test.rest.roll-test.last.roll;
        target_slide=target_early-target_late;
        // Under a live torque servo the target can move. Test residual
        // tracking error, and independently bound total motion by a tooth.
        // No commanded rotation here is credited as actual screw advance.
        slide=raw_slide-target_slide;
        // Independently check release of the axial load, maintenance of the
        // grip, response to the forward pulse and bounded encoder motion.
        const bool low=test.quiet && test.light.n>=35 && std::abs(test.last.force)<=std::max(6.*sF,.50) &&
            std::abs(test.driven.force)<=std::max(6.*sF,.50) &&
            test.start.force-test.last.force>std::max(6.*sF,3.);
        const bool held=min_gap>.0015 && test.driven.torque>.5*test.rise &&
            test.last.torque>=.5*test.rise && best_against>=.2;
        const bool moved=std::abs(motion)>tooth || std::abs(slide)>.2+1.e-7||
            std::abs(remain)>.1+1.e-7 || pulse>=test.cap-1.e-8;
        // Do not accept the servo merely tracking its own preset, or a
        // frozen/slipping sensor that is unresponsive to the challenge.
        const bool reacted=test.light.torque>3.*sM && response>=3.*std::sqrt(2.)*sM;
        decision=!low?-2:!held?-3:moved?-4:!reacted?-5:1;
        if(test.challenge && decision==1){
            // Upper nuisance moment of the unloaded detent (M2 dry-pair
            // model) plus a conservative effective lever for the external
            // axial load. It is an exclusion test, not a preload estimate.
            auto margin=[&](const Window& w){
                return w.torque-3.*sM-.500-.016*(std::abs(w.force)+3.*sF);
            };
            if(std::min(margin(test.rest),margin(test.last))<=0.)decision=-11;
        }
        return true;
    }
};
} // namespace across
