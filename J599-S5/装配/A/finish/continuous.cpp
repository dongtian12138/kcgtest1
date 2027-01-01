#include <memory>
#include <cstdlib>
// Direct continuation. Never command the nut, the plug, or the joint for play.
#include "plant.hpp"
#include "root_bridge.hpp"
#include "transmission.hpp"
#include "load_guard.hpp"
#include "rim.hpp"
#include "transfer_load.hpp"
#include "traction.hpp"
#include "ledger.hpp"
#include "corridor.hpp"
#include "acquisition.hpp"
#include "check.hpp"
#include "retention.hpp"
#include "departure.hpp"
#include <fstream>
#include <sstream>
namespace mating {
// Prospective eligibility of a balanced probe with no credit for axial aid.
// Only the existing filtered bridge samples enter this 100 ms window.
struct GripReserve {
    std::array<tripod::V,24> buffer{};
    tripod::V mean{};
    int count=0;
    void add(const tripod::V& B){
        auto& v=buffer[count++%24];
        for(int i=0;i<3;i++)mean[i]+=(B[i]-v[i])/24.;
        v=B;
    }
    double balanced(double band)const{
        if(count<24)return 0.;
        // 0.12 m nominal gauge coefficient on the upper working surface.
        // Under equal sharing the weakest digit limits the transferable
        // axial moment. No credit for a ridge, axial support or wedging.
        const double usable=std::max(0.,tripod::min3(mean)-band)/.120;
        return 3.*tripod::mu*(.001*tripod::radius)*usable;
    }
    bool eligible(double band)const{return balanced(band)>=.55;}
};

constexpr int COL=24;
inline double smooth(double v){v=std::clamp(v,0.,1.);return v*v*v*(10.+v*(-15.+6.*v));}
// The first three attempts are the low-thrust group. Persistent
// outward motion on each of them admits one back-off. It is done
// INSIDE the original grasp arc. A controller decision can be rebuilt
// after restart from the completed stroke flags, without any true pose.
struct StartRecovery {
    std::array<double,COL> stroke{};
    double shift=0.;
    void choose(const double* plan,const double* history,int current,int mode,const double*& row,bool progressive){
        if(current<=1 || plan[COL+12]==0.)return;
        if(mode!=6 && (mode!=3 || row[7]==0.))return;
        const double* first=nullptr;
        if(progressive){
            int n=0,consecutive=0,reversal=-1;
            for(int k=0;k<current;k++){
                if(plan[k*COL]!=6.)continue;
                if(!first)first=plan+k*COL;
                const auto h=history+k*COL;
                // Only earlier command, peak and terminal encoder advance
                // and commanded approach travel are visible to this policy.
                if(h[16]<0.){reversal=n;consecutive=0;}
                else if(h[0]==4. && h[18]<=first[14]+1.e-8 && h[19]<=-first[14] && h[20]<first[11])
                    ++consecutive;
                else consecutive=0;
                ++n;
            }
            if(!first)return;
            bool reverse=consecutive>=2 && reversal<0;
            if(!reverse && (reversal<0||n>reversal+4))return;
            if(mode==3){
                if(reverse || n==reversal+1)shift=(reverse?-1.:1.)*rad*first[2];
                return;
            }
            std::copy_n(first,COL,stroke.begin());
            if(reverse){stroke[2]*=-1.;stroke[12]+=std::abs(stroke[2])*7.62/360.;}
            row=stroke.data();
            return;
        }
        int prior=0;
        for(int k=0;k<current;k++){
            if(plan[k*COL]!=6.)continue;
            if(prior<3 && history[k*COL]!=4.)return;
            if(prior==0)first=plan+k*COL;
            if(++prior>6)return;
        }
        if(prior<3)return;
        if(mode==3){
            // Move open fingers to the other side. Once back-off ends
            // restore the positive start grip, even after partial motion.
            if(prior==3 || prior==4)
                shift=(prior==3?-1.:1.)*rad*first[2];
            return;
        }
        std::copy_n(first,COL,stroke.begin()); // restart the low-load sequence
        if(prior==3){
            stroke[2]*=-1.;
            // Include the lead of the commanded reverse stroke in the
            // outward allowance. No reverse motion is scored as advance.
            stroke[12]+=std::abs(stroke[2])*7.62/360.;
        }
        row=stroke.data();
    }
};
struct Act {
    double dt;
    Vec goal{};
    V3 digits{};
    double carried=1.;
    Vec low{},bias{};
    int zero=0;
    bool origin=false;
    void sample(const Vec& f,int n){
        if(!origin && n>=480 && n<1440){
            ++zero;
            for(int j=0;j<6;j++)bias[j]+=(f[j]-bias[j])/zero;
        }
        if(n>=1440)origin=true;
        for(int j=0;j<6;j++)low[j]+=dt/(.045+dt)*(f[j]-bias[j]-low[j]);
    }
};
struct Record {
    std::ofstream out;
    explicit Record(const char* path){
        out.open(path);
        if(!out)throw std::runtime_error("cannot create trace");
        out<<"t,index,act,age";
        for(auto group:{"item","nut","hand","command","measure","filter","enc"})
          for(auto field:{"x","y","z","tx","ty","angle"})out<<","<<group<<"_"<<field;
        out<<",play,spin,motor7,line,twist";
        for(auto s:{"pad","jaw","b","n","finger","gap"})for(int j=1;j<=3;j++)out<<","<<s<<j;
        for(auto s:{"body","ring","guide","thread","stop","band","seal","extra","pawl","thrust","bore","clip"}){
          for(auto k:{"count","normal","min","fx","fy","fz","mx","my","mz"})out<<","<<s<<"_"<<k;
        }
        out<<",thread_gap,pairs,joint_margin,clip_positions";
        for(auto s:{"spring","socket_hole","leaf","rubber"})
            for(auto k:{"active","blocks","depth","force","loss","couple"})out<<','<<s<<'_'<<k;
        for(int j=0;j<30;j++)out<<",q"<<j;
        out<<"\n"<<std::setprecision(11);
    }
    void write(Plant& p,int j,int act,double t,Act& a,Sensor& s){
        auto* d=p.d;
        auto body=(p.socket_inv*p.body).values();
        auto nut=(p.socket_inv*p.ring).values();
        out<<d->time<<','<<j<<','<<act<<','<<t;
        for(auto v:{body,nut,p.servo.observation(),a.goal,s.measured,a.low,s.q}){
            for(double x:v)out<<','<<x;
        }
        auto& row=p.row;
        out<<','<<d->qpos[28]<<','<<d->qpos[29]<<','<<d->qpos[6]<<','<<p.wire.y[10]<<','<<p.wire.y[8];
        for(int h=0;h<2;h++)for(int k=0;k<3;k++)out<<','<<(h?d->ctrl[8+k]:d->qpos[kit::digits[k]]);
        for(auto xyz:{row.body,row.ring})for(auto x:xyz)out<<','<<x;
        for(int k=0;k<3;k++)out<<','<<row.body[k]+row.ring[k];
        for(int k=0;k<3;k++)out<<','<<d->ctrl[8+k]-d->qpos[kit::digits[k]];
        for(const auto& g:row.group){
            out<<','<<g.n<<','<<g.normal<<','<<(g.n?g.gap:0.);
            for(auto u:{g.force,g.moment})for(double z:u)out<<','<<z;
        }
        out<<','<<p.mesh.min_d<<','<<p.mesh.list.size()<<','<<p.servo.min_margin<<','<<p.pack.wet;
        for(auto& u:p.pack.stats)out<<','<<u.active<<','<<u.blocks<<','<<u.max_mm<<','<<u.pressure<<','<<u.loss<<','<<u.couple;
        for(int i=0;i<30;i++)out<<','<<d->qpos[i];
        out<<'\n';
    }
};
#include "station.hpp"
void execute(Plant& p,Trial& trial,const std::vector<float>& residual,const double* table,int count,
    double* out,int stride,const char* log,int fast,int at,const char* source,const char* mesh,int options,const double* steering){
    ClearanceTurn channel(steering);
    // Narrow a requested sweep at an occluded exit. This modifies only
    // actuator targets. The unlimited request and the actual executed
    // travel are both logged. The shutter is not triggered again.
    std::vector<double> shorter;
    if(steering[0]==2.){
        // Use the planned finite angular stroke to position the
        // operating interval away from the constrained side. Its endpoints
        // remain within the measured and travel-limited optical corridor.
        for(int g=0;g<count;g++)if(table[g*COL]==6.){
            const double available=std::max(0.,steering[8]-table[g*COL+2]);
            channel.center+=.5*rad*available*steering[9];
            break;
        }
        shorter.assign(table,table+count*COL);
        bool launched=false;
        for(int g=0;g<count;g++){
            auto v=shorter.data()+g*COL;
            if(v[0]==6.){
                launched=true;
                const double take=std::min(steering[8],v[2]);
                v[1]*=take/v[2];v[2]=take;
            }else if(v[0]==3. && v[7]>0.){
                v[7]=std::min(v[7],(launched?1.:.5)*steering[8]);
            }
        }
        table=shorter.data();
    }
    auto* d=p.d;
    Record rec(log);
    separating::Cylinder::Scoped scope(p.filter,p.m,d,!std::getenv("KCG_ORIGINAL"));
    const double dt=p.sys.dt;
    Act a{dt};
    for(int k=0;k<3;k++)a.digits[k]=d->ctrl[8+k];
    // Same digitiser, quantisation and delivery. After body handoff, keep
    // the two bending moments instead of projecting them into planar force.
    Trial channels=trial;
    Digitizer wrist(channels);
    const int subdiv=p.sys.hz/1920;
    Sensor sensor(trial,residual,1./1920.);
    Ledger ledger(log,fast>1);
    // Pure observer. Never supplies a motion target or a sensed status.
    sheets::Audit monitor;
    monitor.init(mesh);
    std::ofstream intersections(std::string(log)+".mesh",std::ios::binary);
    if(!intersections)throw std::runtime_error("mesh log unavailable");
    auto begin=std::chrono::steady_clock::now();
    const bool verbose=std::getenv("CONNECTOR_TRACE")!=nullptr;
    if(options!=13)throw std::runtime_error("L controller only");
    constexpr bool guarded=true,share=true,use_feed=true;
    transducer::RootBridge daq(p.m,trial.seed);
    flexion::Channel bridge;
    flexion::Flow motion;
    std::ofstream guards(std::string(log)+".guard",std::ios::binary);
    guards.exceptions(std::ios::badbit|std::ios::failbit);
    std::ofstream events(std::string(log)+".events");
    events.exceptions(std::ios::badbit|std::ios::failbit);
    events<<"step,index,event,peak_N,fast_N,bend_Nm,flag,quiet_ticks\n"<<std::setprecision(16);
    transfer_j::Handoff release{};
    transfer_j::Test clamp;
    transfer_j::Evidence provisional{};
    tripod::Transfer transition{};
    std::ofstream timeline(std::string(log)+".transfer_state");
    timeline.exceptions(std::ios::badbit|std::ios::failbit);
    timeline<<"index,step,hit,evidence,drop_N,light_N,light_Nm,minB_Nm,final_N,final_Nm,final_minB,final_maxB,old_ready,new_ready,alarm\n"<<std::setprecision(16);
    std::ofstream packets(std::string(log)+".bridge",std::ios::binary);
    packets.exceptions(std::ios::badbit|std::ios::failbit);
    std::ofstream vote(std::string(log)+".qualification");
    vote.exceptions(std::ios::badbit|std::ios::failbit);
    vote<<"turn,step,condition,prior,eligible,total_capacity,balanced_capacity,early,above_work,old_vote,retry,stop,current,reverse_count,reduce_support,settle_blocks,request_support,beyond_detent,ambiguous,pressure_test,observed_decrease,delta_load_N\n"<<std::setprecision(16);
    std::ofstream proof_state(std::string(log)+".preload");
    proof_state.exceptions(std::ios::badbit|std::ios::failbit);
    proof_state<<"index,turn,assisted,armed,loaded_N,loaded_Nm,relieved_N,relieved_Nm,observable,transfer,lever_mm,spread_mm,excess_mm,positive,stable,quiet,accepted,pause,early_F,late_F,early_M,late_M,max_open_rad,min_opening_Nm,early_root_Nm,late_root_Nm,bridge_band_Nm\n"<<std::setprecision(16);
    std::ofstream transfer_log(std::string(log)+".reserve");
    transfer_log.exceptions(std::ios::badbit|std::ios::failbit);
    transfer_log<<"index,turn,step,active,valid,alarm,pulse_deg,total_deg,room_deg,force_target_N,arm_roll_deg,net_work_J,drive_N,drive_Nm,braked_N,braked_Nm,weak_root_Nm,lever_mm,spread_mm,excess_mm,positive,elastic_relief,release_cmd_mm,encoder_out_mm\n"<<std::setprecision(16);
    std::ofstream decision_time(std::string(log)+".unload");
    decision_time.exceptions(std::ios::badbit|std::ios::failbit);
    decision_time<<"index,step,turn,stage,ready,armed,positive,low_force_N,low_torque_Nm,min_bend_Nm,invalid\n"<<std::setprecision(16);
    auto write_unload=[&](int op,int t,const char* phase,bool ready,bool refused){
        decision_time<<op<<','<<t<<','<<release.station<<','<<phase<<','<<ready<<','<<release.armed
             <<','<<provisional.positive<<','<<clamp.unloaded.axial<<','<<clamp.unloaded.torque<<','
             <<flexion::low(clamp.relief)<<','<<refused<<'\n';
        decision_time.flush();
    };
    std::ofstream progress_log(std::string(log)+".engagement");
    progress_log.exceptions(std::ios::badbit|std::ios::failbit);
    progress_log<<"index,within_strokes,feed_low_mm,allowance_mm,established,backoff_suppressed,relative_depth_mm,anchor_mm,near,qualified_mm,min_travel_mm,kinematic_candidate\n"<<std::setprecision(15);
    std::ofstream overload(std::string(log)+".equilibrium");
    overload.exceptions(std::ios::badbit|std::ios::failbit);
    overload<<"index,step,time_s,min_root_Nm,max_root_Nm,band_Nm\n"<<std::setprecision(16);
    std::ofstream alloc_file(std::string(log)+".allocation",std::ios::binary);
    alloc_file.exceptions(std::ios::badbit|std::ios::failbit);
    std::ofstream marks(std::string(log)+".datum");
    marks.exceptions(std::ios::badbit|std::ios::failbit);
    marks<<"index,step,success,attempt,reference,observed,advance,delta,axial_N,minB_Nm,spread_mm,n,peak_N,travel,operating,near,reject\n"<<std::setprecision(16);

    const double* last_unload=nullptr;

    for(int i=0;i<count;i++){
        const auto* row=table+COL*i;
        if(row[0]==11.)last_unload=row;

    }
    if(!last_unload)throw std::runtime_error("missing proof limits");
    std::ofstream locklog(std::string(log)+".lock"),sense(std::string(log)+".sensing",std::ios::binary);
    locklog.exceptions(std::ios::failbit|std::ios::badbit);sense.exceptions(std::ios::failbit|std::ios::badbit);
    locklog<<"index,op,step,candidate,decision,zone,zone_arm,loaded_grips,load_start_deg,early_deg,high_seconds,open_N,open_Nm,sigma_N,sigma_Nm,trial_step,trial_end,low_N,low_Nm,high_N,high_Nm,rest_N,rest_Nm,delta_Nm,trial_turn_deg,drift_deg,drift_mm,min_gap_rad,exit,thrust_N,light_N,light_Nm,first_mm,confirming,pass_count,proof_F0,proof_M0,early_retreat_mm,rolling_Nm,turn_Nm,excess_Nm,rolling_n,opened,low_ready_s,low_stable,low_samples,preceding_strong,preceding_estimate_deg,roll_sigma_Nm,measured_drift_deg,command_drift_deg\n"<<std::setprecision(16);
    // Each record is complete when issued. These data are outputs only.
    std::ofstream decision_log(std::string(log)+".policy");
    decision_log.exceptions(std::ios::failbit|std::ios::badbit);
    decision_log<<"index,record,flags,step,turn_samples,wrist_deg,axial_mm,Favg_N,Mavg_Nm,"
        "est_turn_deg,unc_turn_deg,gap_deg,est_total_deg,unc_total_deg,anchor_deg,old_cmd_deg,"
        "ref_adv_mm,command_deg,proposal,probe_from,probe_to,probe_code,probe_cmd_deg,probe_wrist_deg,"
        "proof_half_range_deg,force_before_N,force_light_N,force_back_N,force_after_N,"
        "moment_light_Nm,moment_back_Nm,moment_after_Nm,moment_peak_Nm,opposition_s,"
        "residual_mm,active_wrist_deg,stop,zone_estimate,zone_original,grip_relief_rad,probe_nominal_s,"
        "height_feed_mm,height_sd_mm,reverse_state,reverse_ratio,r_left,r_right,power_share,runner,ripple_Nm,reverse_z_mm,reverse_zwidth_mm\n"<<std::setprecision(16);
    Memory memory{};
    across::Departure release_witness{};
    double final_escape=0.;
    int retained=-1;
    int reversed_sectors=0;
    bool repeat_backoff=false;
    bool next_supported_test=false,changed_support=false;
    int extra_settle=0;
    double prior_support=0.,prior_noise=0.;
    bool challenge_support=false;
    bool reverse_next=false,reverse_done=false,loaded_drag=false;
    GripReserve reserve_guard{};
    bool confirm_once=false,reject_traction=false,early_brake=false;
    bool uncertain=false,abort_clear=false;
    for(int i=0;i<count;i++){
        const auto* action=table+i*COL;
        if(int(action[0])==10)final_escape=action[4];
    }
    auto& [step,torqued,engaged,largest,recover,grasp_pose,gain_z,z_origin,z_reference,
           sweep,return_z,tests,sample_height,recent,recorded,open_twist,lifted,last_climb,loss_angle,history,reference,reg,mark]=memory;
    a.dt=1./240.;

    auto high_work=[&](){
        const auto& trial_pulse=clamp.challenge;
        const double allowance=std::max(0.,trial_pulse.start-trial_pulse.settled.q)+.20;
        const double threshold=.55+3.*reference.sm;
        return early_brake && trial_pulse.moving.m>threshold &&
               trial_pulse.work>threshold*allowance*rad && clamp.high.torque>threshold;
    };
    if(at<0||at>=count)throw std::runtime_error("action out of range");
    if(at)Station(source,true).visit(at,p,memory,a,sensor,wrist,out,daq,bridge,release,clamp,motion);
    // The handoff can be earlier or later than the nominal free motion.
    // Save only the increment of the requested trajectory here. It is
    // never reconstructed from actual shell depth or from a contact flag.

    for(int j=at;j<count;j++){
        if(j>=3)channels.application=0.;
        const auto* r=table+COL*j;
        auto* m=out+COL*j;
        int mode=int(r[0]),N=std::lround(r[1]/dt); 
        // Return to a 60 degree palm in the transfer. Align the clear
        // sector before passing the exposed middle phalanges.
        const bool spread=share && mode==3 && !engaged && r[4]<-5.;
        if(spread&&!channel.valid)throw std::runtime_error("no cable view");
        const double palm0=d->ctrl[7];
        // Even exhaustion of the motion budget must execute the physical
        // unloading and local clearance sequence. It cannot authorise escape.
        const bool final_unload=engaged && j>=count-10 && j<count-5;
        if((torqued && (mode<7||mode==12)) || (!torqued && mode>=7&&mode!=12&&!final_unload)){
            m[0]=-1.;continue;
        }
        // During a completed reverse-to-forward pair, the ordinary
        // post-turn dwell is preserved. If the bridge, grip or supervisor
        // no longer permits transfer, run the original opening sequence.
        if(retained>=0 && j>retained+1){
            if(reg.active || bridge.bad || tripod::min3(bridge.smooth)<=.5)retained=-1;
            else if(mode==6)retained=-1;
            else {m[0]=-1.;continue;}
        }
        StartRecovery rescue;
        const Acquisition grip_history(table,out,j,COL,history,trial.quant);
        if(!torqued)rescue.choose(table,out,j,mode,r,guarded);
        const bool existing=grip_history.travelling;
        const bool skip=existing && (rescue.shift<0. || (mode==6 && r[2]<0.));
        if(skip){rescue.shift=0.;r=table+COL*j;}
        if(mode==3 && r[7]!=0. && engaged){
            // Height alone is stale until the next open grip. Require
            // actual high loss in the just-finished turn, or two observed
            // increments confirming a lack of feed.
            // The nut can traverse its full 1 mm float before
            // the shell advances. Consistent height gains outside the
            // float rule out this recovery. One isolated low increment
            // requires independent support from this turn's wrench.
            reverse_next=mark.count>=2. && mark.advance<1.+.35 && mark.stalled>0. &&
                  !mark.bearing && !reverse_done && (loaded_drag || mark.stalled>=2.);
            if(repeat_backoff && !reg.active && !bridge.bad)reverse_next=true;
            if(reverse_next)rescue.shift=-rad*r[7];
            else if(reverse_done)rescue.shift=rad*r[7];
        }
        if(mode==6 && reverse_next){
            for(int k=0;k<j;k++)if(table[k*COL]==6.){
                std::copy_n(table+k*COL,COL,rescue.stroke.begin());
                break;
            }
            rescue.stroke[2]*=-1.;
            rescue.stroke[12]+=std::abs(rescue.stroke[2])*7.62/360.;
            r=rescue.stroke.data();reverse_done=true;reverse_next=false;
        }
        if(mode==6 || (mode==9 && j>0 && table[COL*(j-1)]==6)){
            std::string key=std::string(log)+".at_"+std::to_string(j);
            Station(key,false).visit(j,p,memory,a,sensor,wrist,out,daq,bridge,release,clamp,motion);
        }
        // A confirmed tool-clear inspection has already opened the jaws
        // and moved up. Do not re-apply load just to open them a second time.
        if(release.passed&&j>=count-10&&j<count-5){m[0]=-1.;continue;}
        if(mode==6&&!engaged){
            engaged=true;
            z_origin=sensor.q[2];z_reference=a.goal[2];
        }
        if(mode==6){grasp_pose=a.goal;recover=false;}
        // The grip forecast uses a measured advance and the absence of
        // lost purchase. The retained output slots below contain only
        // the stop reason and encoder displacement, never a simulated depth.
        constexpr bool probe=false,confirming=false,past_excess=false;
        const double past_estimate=0.,running=reference.maximum,run_noise=reference.run_sigma;
        const int n_running=reference.references;
        if(mode==6){
            // A terminal hypothesis uses three sources. The encoder
            // withdrawal from the first reference and the lead odometer
            // agree to within the available compliance. Neither certifies load.
            const bool approach=mark.high&&mark.bearing&&r[2]>0.;
            changed_support=false;extra_settle=0;
            reserve_guard={};early_brake=false;motion.begin();
            clamp.begin(approach && (motion.plausible(r[17])||mark.advance>=r[11]));
            provisional={};transition={};
            progress_log<<j<<','<<grip_history.resolving_strokes<<','<<grip_history.advance<<','
              <<grip_history.allowance<<','<<existing<<','<<skip<<','<<z_origin-sensor.q[2]<<','
              <<history.center(0.)<<','<<clamp.enabled<<','<<motion.mm()<<','<<motion.minimum(r[17])<<','<<approach<<'\n';
        }
        const bool close=clamp.enabled;
        const bool support=mode==6 && close && r[2]>0.;
        const double thrust=mode==6?(support?24.:r[3]):0.;
        double build_time=support?3.:0.;
        bool building=support;
        N+=int(std::lround(build_time/dt));
        if(mode==12)mark.begin(a.goal[2],a.digits);
        if(release.station>=0 && j==release.station+3 && (mode==2||mode==7)){
            const double light=table[COL*release.station+19];
            const bool legacy=clamp.ready(reference.sf,reference.sm,light,bridge.band());
            const bool ready=transition.open(clamp.unloaded.axial,clamp.unloaded.torque,clamp.relief,reference.sf,reference.sm,bridge.band(),light);
            const bool refused=clamp.challenge.active&&(!ready||clamp.challenge.violation);
            if(clamp.challenge.active){
                timeline<<j<<','<<step<<','<<transition.trigger<<','<<transition.witness<<','<<transition.drop<<','
                    <<transition.force<<','<<transition.moment<<','<<tripod::min3(transition.flex)<<','<<clamp.unloaded.axial<<','
                    <<clamp.unloaded.torque<<','<<tripod::min3(clamp.relief)<<','<<tripod::max3(clamp.relief)<<','
                    <<legacy<<','<<ready<<','<<clamp.challenge.violation<<'\n';
                timeline.flush();
            }
            write_unload(j,step,"before",ready,refused);
            if(refused)release.armed=false; // continue into an actual unload
        }
        if(mode==7){
            release_witness.begin(sensor.q[2],final_escape);
            mode=2;
        }
        if(mode==9)mode=0;
        if(mode==10)mode=3;
        if(mode==11)mode=5;
        // A shift toward positive wrist roll leaves less room for a
        // positive pre-rotation (negative q7) during the first open move.
        // Only the joint encoder and model travel are read, before motion.
        double pre=r[7];
        if(guarded&&mode==3&&!engaged&&pre>0.){
            for(int u=j+1;u<count;++u)if(table[u*COL]==6.){
                pre=std::min(pre,.5*table[u*COL+2]);break;
            }
        }
        if(mode==3 && !engaged && r[7]>0. && steering[0]!=2.) {
            const auto* fk=p.servo.m;
            const double* soft=fk->numeric_data+fk->numeric_adr[mj_name2id(fk,mjOBJ_NUMERIC,"soft_rad")];
            const double q7=p.servo.enc->qpos[6];
            const double room=(q7-soft[12])/rad;
            pre=std::clamp(room-4.,0.,pre);
        }
        // Return to an absolute start of the swept sector after each
        // partial or complete stroke. This avoids accumulating a rewind.
        double window_start=channel.center+pre*rad;
        if(mode==3&&engaged&&r[7]!=0.){
            double sense=1.;
            if(rescue.shift<0.)sense=-1.;
            else if(rescue.shift==0. && grasp_pose[5]<channel.center)sense=-1.;
            window_start=channel.center+sense*.5*r[7]*rad;
        }
        Vec start=a.goal;
        auto old=a.digits;
        double load=a.carried;
        across::TurnSummary inputs{};
        across::Proof check{};
        across::LoadCurve curve{};

        bool redistributed=false;
        // Every standard closure is preceded by an open-finger settled
        // pause, after pre-rotation (first grip) or open rewind (later grips).
        const bool zero_window=int(r[0])==0 && j+1<count && j>0 && table[COL*(j-1)]==3. &&
                           (table[COL*(j+1)]==2.||table[COL*(j+1)]==12.);
        rewind_sense::History backoff;
        rewind_sense::Estimate reverse;
        bool guided=false, zone_estimate=false,zone_original=false;
        const int operation=int(r[0]);
        double stable=0.,loss=0.,back_push=0.;
        double initial_resistance=0.,early_resistance=0.;
        bool early_peak=false,early_retreat=false;
        bool opposed_at_start=false;

        const double held_start=sensor.q[2], twist_start=sensor.q[5];
        double advance=0.,rotation=0.,jam=0.;
        double brake_start=-1.;
        // Four time constants of the common wrist filter. Integrate a
        // smooth decreasing rate over that interval. Its integral is
        // exactly half the interval, so command distance is preserved.
        const double brake_time=std::min(4.*.045,mode==6?r[8]:0.);
        ledger.phase={};
        m[1]=d->time;
        m[11]=1.e6;m[12]=1.e6;m[13]=1.e6;
        const bool open_test=mode==3&&engaged&&r[4]>0.&&r[4]<10.&&r[7]==0.;
        if(open_test){N+=p.sys.hz;release.reset();}
        auto& test=clamp.challenge;
        bool yielding=false;
        double light_origin=0.;
        transfer_j::Window before_brake{},brake_block{};
        int settle_blocks=0;
        bool waiting_for_rest=false;

        if(mode==5 && release.armed){
            const auto key=std::string(log)+".transfer_at_"+std::to_string(j);
            Station(key,false).visit(j,p,memory,a,sensor,wrist,out,daq,bridge,release,clamp,motion);
        }
        if(mode==5 && release.station>=0){
            const auto* plan=table+COL*release.station;
            const double room=plan[2]-out[COL*release.station+16];
            test.begin(clamp.enabled&&release.armed,room,last_unload[10],
                       clamp.high.axial,reference.ref_f,r[2]);
            changed_support=test.active&&next_supported_test;
            if(test.active)N+=std::lround((transfer_j::duration+3.25)/dt);
        }
        tripod::Output load_report{};
        const auto lifted_z=mark.estimate-tripod::hover;
        const int planned_steps=N;
        const bool approach_guard=mode==4 || (mode==3 && r[11]>0.) ||
            (mode==0 && j>0 && int(table[(j-1)*COL])==4);
        bool denied=false;
        for(int i=0;i<N;i++){
            p.step(a.carried);
            daq.sample(daq.section(p.m,d),step+1,p.sys.hz,packets);
            // Both read at the PRE-step pose. Distinguish physical motion,
            // solver penetration, and a geometric contradiction.
            const auto hit=monitor.scan(threaded::Xform(p.mesh.frame));
            const double obs[]={p.mesh.min_d,p.row[THREAD].normal,hit.proper,hit.length};
            intersections.write(reinterpret_cast<const char*>(obs),sizeof(obs));
            if(!intersections)throw std::runtime_error("mesh log unavailable");
            if((step+1)%subdiv==0){
                auto u=wrist.observe(d->sensordata,p.servo,step/subdiv);
                sensor.measure(step/subdiv,p.servo.observation(),u);
            }
            step++;
            if(step%(8*subdiv)==0){a.dt=1./240.;a.sample(sensor.measured,step/subdiv);
                recent[recorded%recent.size()]=a.low[5];++recorded;}
            double age=(i+1)*dt,ramp=smooth(age/r[1]);
            if(spread && step%(8*subdiv)==0)d->ctrl[7]=palm0+ramp*(60.*rad-palm0);
            const auto& f=a.low;
            bool stop=false;
            const auto packet=across::Packet::from(sensor.q,f);
            const bool delivered=(step%(8*subdiv)==0);
            std::array<double,3> finger_packet{};
            const V3 previous_command=a.digits;
            if(delivered){
                for(int k=0;k<3;k++)finger_packet[k]=quant(d->qpos[kit::digits[k]],kit::tick);
                bridge.observe(daq.digital,daq.frame,zero_window&&age>=r[1]-.125);

                const auto& v=bridge;
                const double report[]={double(step),double(j),double(mode),double(daq.frame),
                    daq.digital[0],daq.digital[1],daq.digital[2],
                    v.smooth[0],v.smooth[1],v.smooth[2],
                    v.zero[0],v.zero[1],v.zero[2],
                    v.sigma[0],v.sigma[1],v.sigma[2],
                    reg.base,reg.model.axial_sum,reg.model.twist,bridge.band(),
                    double(bridge.bad||tripod::saturated(daq.digital)),double(clamp.enabled),double(bridge.ready),double(mode==4||mode==6)};
                alloc_file.write(reinterpret_cast<const char*>(report),sizeof(report));
                // Persist the actual decision inputs before the new command.
                double data[]={double(step),double(j),packet.force,packet.moment,packet.z,packet.roll,
                    finger_packet[0],finger_packet[1],finger_packet[2],a.goal[2],a.goal[5]/rad,a.digits[0],a.digits[1],a.digits[2]};
                sense.write(reinterpret_cast<char*>(data),sizeof(data));
                // Only the digitised packet that just arrived is eligible.
                // At ordinary and budget-end grips the relative phases agree.
                const int phase=mode==6 ? 0 : j-release.station;
                if(mode==6 || (release.station>=0&&(phase==2||phase==3)))
                    clamp.sample(phase,packet.force-reference.ref_f,packet.moment-reference.ref_m,
                                 packet.roll,bridge.raw);
                if(mode==5&&test.active&&(test.n<transfer_j::length||waiting_for_rest)){
                    if(reg.active)test.violation=true;
                    const double F=packet.force-reference.ref_f,T=packet.moment-reference.ref_m;
                    bool decision=false;
                    if(test.n<transfer_j::length){
                        if(test.n>=transfer_j::length-48&&test.n<transfer_j::length-24)
                            before_brake.add(F,T,packet.roll,bridge.raw);
                        test.observe(F,T,packet.roll,bridge.raw);
                        decision=test.n==transfer_j::length;
                    }else{
                        // The wrist target is held. Continue measuring actual
                        // work, including any movement of the encoded angle.
                        test.work+=.5*(T+test.prev_m)*(test.prev-packet.roll)/across::to_deg;
                        test.prev=packet.roll;
                        test.prev_m=T;
                        brake_block.add(F,T,packet.roll,bridge.raw);
                        if(brake_block.n==24){
                            before_brake=test.settled;
                            test.settled=brake_block;
                            brake_block={};decision=true;
                        }
                    }
                    if(decision){
                        const auto& w=test.settled;
                        const bool still=std::abs(w.f-before_brake.f)<=3.*std::sqrt(2.)*reference.sf &&
                             std::abs(w.m-before_brake.m)<=3.*std::sqrt(2.)*reference.sm &&
                             std::abs(w.q-before_brake.q)<=.20+1.e-8;
                        if(!settle_blocks){
                            const auto first_window=test.measure(reference.sf,reference.sm,bridge.band());
                            const bool unresolved=first_window.observable && !first_window.positive &&
                                    first_window.lever>first_window.spread && !high_work() &&
                                    reserve_guard.eligible(bridge.band()) && early_brake;
                            waiting_for_rest=unresolved;
                        }
                        waiting_for_rest=waiting_for_rest && !still && !test.violation;
                        if(waiting_for_rest){
                            if(settle_blocks>=10){test.violation=true;waiting_for_rest=false;}
                            else {++settle_blocks;extra_settle=settle_blocks;N+=p.sys.hz/10;}
                        }
                    }
                }
                const double brake_end=transfer_j::duration+.1*settle_blocks;
                if(mode==5&&test.active&&age<=brake_end)light_origin=sensor.q[2];
                if(mode==5&&test.active&&age>brake_end&&!test.violation)
                    transition.add(step,packet.force-reference.ref_f,packet.moment-reference.ref_m,packet.roll,
                        bridge.raw,test.settled.f,test.settled.m,table[COL*release.station+19],
                        reference.sf,reference.sm,bridge.band());
                if(release.station>=0&&phase==3&&clamp.opening==120&&i<p.sys.hz/2){
                    provisional=clamp.forecast(reference.sf,reference.sm,table[COL*release.station+19],bridge.band());
                    const double light=table[COL*release.station+19];
                    provisional.transfer=release.armed && transition.open(clamp.unloaded.axial,clamp.unloaded.torque,
                        clamp.relief,reference.sf,reference.sm,bridge.band(),light) &&
                        tripod::max3(clamp.opened.ab)<bridge.band();
                    write_unload(j,step,"partial",provisional.transfer,false);
                }
                if(open_test&&i>=N-3*p.sys.hz/4){
                    double err=0.;
                    for(int k=0;k<3;k++)err=std::max(err,std::abs(a.digits[k]-finger_packet[k]));
                    auto& slot=i<N-p.sys.hz/2?release.early:release.late;
                    if(i<N-p.sys.hz/2||i>=N-p.sys.hz/4)
                        slot.add(packet.force-reference.ref_f,packet.moment-reference.ref_m,packet.roll,bridge.raw,err);
                }
                if(j==count-1&&i>=N-3*p.sys.hz)
                    release_witness.observe(packet,finger_packet,a.digits,reference);
                if(zero_window&&age>=r[1]-.125){
                    reference.rest.sample(packet.force,packet.moment,packet.z,packet.roll);
                    for(int k=0;k<3;k++)reference.digit_error=std::max(reference.digit_error,std::abs(a.digits[k]-finger_packet[k]));
                }
            }
            if(mode==6&&delivered&&!check.active){
                motion.observe(packet.roll,packet.force-reference.ref_f,packet.moment-reference.ref_m,reference.sf,reference.sm,bridge);
                reserve_guard.add(bridge.smooth);
                curve.observe(packet,reference,.001*r[7],r[19],r[23]);
                inputs.sample(packet);
                if(r[2]<0.)backoff.sample(packet.roll,sensor.measured[5]*.001);
            }
            if(mode==12){
                const bool done=mark.sample(dt,age,sensor.q[2],finger_packet,bridge.smooth,bridge.raw,
                                            f[2]-reference.ref_f,delivered);
                if(mark.phase==2. && reg.off_crown){
                    // Clear the sloped lip and regrasp the cylindrical
                    // band after an overload. One bounded recovery only
                    // at the same measured registration.
                    mark.high=0.;mark.chosen=tripod::barrel;
                    reg.off_crown=0.;
                }
                a.digits=mark.cmd;a.goal[2]=mark.goal;
                if(done){stop=true;m[0]=mark.reject?-1.:1.;}
            }else if(mode==1){
                // Follow the free stroke up to nominal handoff. A persistent
                // rise in reaction, even earlier, requests transfer of the grasp.
                const double v=std::clamp(1.6*(r[3]-f[2]),-r[4],r[4]);
                // One optional stroke, up to the play of the ring in this
                // model. Never open the fingers on mere exhaustion of travel.
                const double distance=r[2]+r[7];
                a.goal[2]=std::max(start[2]-distance,a.goal[2]-dt*v);
                for(int k=0;k<2;k++)a.goal[k]+=dt*r[6]*(f[k]-.35*(a.goal[k]-start[k]));
                stable=f[2]>r[5]?stable+dt:0.;
                // Very early resistance can be the cylindrical guide rubbing.
                // At this point permit a small angular yield in response to
                // lateral load. No insertion depth, contact ID or key angle.
                const double feed=held_start-sensor.q[2];
                if(r[8]>0. && feed<r[8] && stable>=r[11])guided=true;
                if(guided){
                    for(int k=0;k<2;k++){
                        const int j=k==0?4:3;
                        const double sign=(k==0?1.:-1.);
                        a.goal[j]=std::clamp(a.goal[j]+dt*(sign*r[9]*f[k]-.25*a.goal[j]),-rad,rad);
                    }
                    m[20]=1.;
                }
                if((stable>=(guided?r[10]:.14) && (!guided||feed>=r[8])) ||
                   (r[7]==0. && a.goal[2]<=start[2]-r[2]+1.e-10)){
                    stop=true;m[0]=stable>=.14?1.:2.;
                }
            }else if(mode==2){
                // Smooth controlled opening and transfer of expected payload compensation.
                for(int k=0;k<3;k++){
                    const double aim=engaged?std::min(old[k],r[k+2]):r[k+2];
                    if(!reg.active)a.digits[k]=old[k]+ramp*(aim-old[k]);
                }
                a.carried=load+ramp*(r[5]-load);
            }else if(approach_guard&&reg.active){
                // Continue applying the opening law without moving the wrist.
            }else if(mode==3 && r[11]>0.){
                // Restore measured axial support before applying torsion.
                // The wrist can withdraw the whole floating coupling when
                // a commanded probe is interpreted as a failed encoder event.
                // Keep the feed within one nut float and the original speed.
                const double target=table[COL+5];
                const double vlim=table[COL+4];
                const double delta=f[2]-reference.ref_f-target;
                const double rate=std::clamp(1.6*delta,-vlim,vlim);
                a.goal[2]=std::clamp(a.goal[2]+dt*rate,start[2]-r[11],start[2]+r[11]);
                m[18]=sensor.q[2]-held_start;
                m[19]=a.goal[2]-start[2];
            }else if(mode==3){
                // Tool-centred rotation or translation, increments only.
                for(int k=0;k<6;k++)a.goal[k]=start[k]+ramp*(k==5?pre:r[k+2])*(k>=3?rad:1.);
                if(sample_height && r[7]!=0.){
                    a.goal[2]=start[2]+ramp*(lifted_z+r[8]-start[2]);
                    if(recover)for(int k:{0,1,5})a.goal[k]=start[k]+ramp*(grasp_pose[k]-start[k]);
                }else if(recover && r[7]!=0.) {
                    // Back to the last grasp pose with open fingers after climbing.
                    for(int k:{0,1,2,5})a.goal[k]=start[k]+ramp*(grasp_pose[k]+(k==2?r[8]:0.)-start[k]);
                }
                if(engaged&&r[7]!=0.&&reg.anchored)
                    for(int k=0;k<2;k++)a.goal[k]=start[k]+ramp*(reg.anchor[k]+reg.adjust[k]-start[k]);
                if(spread)a.goal[2]=start[2]-ramp*tripod::hover;
                if(spread)a.goal[5]=start[5]+smooth(age/(.5*r[1]))*(channel.center-start[5]);
                else if(r[7]!=0.)a.goal[5]=start[5]+ramp*(window_start-start[5]);
            }else if(mode==4){
                // Commands are applied once per control packet below.
            }else if(mode==8){
                a.goal[5]=start[5]+ramp*(channel.center-start[5]);
            }else if(mode==6){
                // Inward speed is a compliant servo on wrist reaction.
                // The screw lead supplies a feed-forward velocity, never a position constraint.
                // Mobilise tangential support before a prolonged static
                // press can put one pad on the edge of its axial cone.
                if(building && delivered && f[2]-reference.ref_f>=.5*thrust && age<=build_time){
                    build_time=age;N=i+1+std::lround(r[1]/dt);building=false;
                }
                const double moving=std::max(0.,age-build_time);
                double virtual_time=moving,scale_time=1.;
                ramp=smooth(virtual_time/r[1]);
                // Reserve the full 5.5 degree transfer sector including
                // deceleration, still respecting the 56 degree cable sweep.
                const double envelope=r[2]*smooth((moving+.5*brake_time)/r[1]);
                const bool reserve=envelope>=r[2]-last_unload[10];
                // Re-seat only within one pawl pitch (7.5 deg), with
                // the normal speed ramp, full brake and proof reserve.
                const bool one_pitch=confirm_once && std::abs(envelope)>=360./48.-std::abs(r[2])*1.875*dt/r[1];
                if((support||confirm_once) && brake_start<0. && brake_time>0. &&
                   (jam>=.10 || reserve || one_pitch) && moving+brake_time<r[1])brake_start=moving;
                if(brake_start>=0.){
                    const double x=std::clamp((moving-brake_start)/brake_time,0.,1.);
                    scale_time=1.-smooth(x);
                    virtual_time=brake_start+brake_time*(x-x*x*x*x*(2.5-3.*x+x*x));
                    ramp=smooth(virtual_time/r[1]);
                }
                const double u=std::clamp(virtual_time/r[1],0.,1.);
                const double requested_rate=r[2]*30.*u*u*(1.-u)*(1.-u)/r[1];
                double speed=requested_rate*scale_time;
                a.goal[5]=start[5]-rad*r[2]*ramp;
                double v=std::clamp(r[9]*(7.62/360.)*speed+(thrust-f[2])*r[4],-r[5],r[5]);
                rotation=r[2]*ramp;
                if(support){
                    // Compensate the unit-rate wrist position correction while
                    // maintaining the measured support. No true lead or depth.
                    const double target=thrust*smooth(age/1.5);
                    v=std::clamp((7.62/360.)*speed+.26*(target+reference.ref_f-f[2])
                            +.65*(a.goal[2]-sensor.q[2]),-r[5],r[5]);
                }
                a.goal[2]-=dt*v;
                sample_height=r[16]>0.;
                if(sample_height){
                    // A short stroke of axial compliance is possible around a
                    // coarse grasp. No accumulated feed-through on slipping turns.
                    const double expected=use_feed?history.prediction(rotation,r[16]):
                        std::min(r[16],(sweep+rotation)*7.62/360.);
                    const double predicted=std::clamp(expected-history.center(0.),-1.2,1.2);
                    const double center=mark.estimate-mark.chosen-predicted;
                    a.goal[2]=std::clamp(a.goal[2],center-(support?5.:r[17]),center+(support?1.5:r[17]));
                }

                const double moved=held_start-sensor.q[2];
                advance=std::max(advance,moved);
                largest=std::max(largest,gain_z+moved);
                // A sustained outward movement during forward rotation is loss of
                // purchase. Disengage before rewinding and retry from the same height.
                loss=(advance-moved>(support?2.5:r[12])&&r[12]>0.)?loss+dt:0.;
                // A rise of torsion alone also occurs on a pawl tooth.
                // Look for coexisting axial reaction and lag during a loaded turn.
                const bool stalled=advance-moved>=r[14]-1.e-8 || f[2]>=r[13]+r[15];
                stable=(f[5]>r[7]&&f[2]>=r[13]&&stalled)?stable+dt:0.;
                if(r[18]>0.){
                    // An episode of sustained resistance before axial travel is
                    // just a regrasp. Near the expected end, confirm on another
                    // stroke with the same finger preload. Exclude unladen rewinds.
                    zone_original=mark.advance>=r[11];
                    zone_estimate=use_feed && history.lower()>=r[11];
                    const bool zone=zone_original || zone_estimate || tests>0;
                    if(support?(f[5]-1000.*reference.ref_m>715. && f[2]-reference.ref_f>16. && moving>0.):
                        (f[5]>r[7] && f[2]>r[13] && requested_rate>r[20]))jam+=dt*scale_time;
                    else jam=std::max(0.,jam-2.*dt);
                    // A sustained climb under torsion can be more informative than
                    // a single detent peak. Use encoder motion, not a motor target.
                    const bool contra = r[22]>0. && twist_start-sensor.q[5]>rad &&
                        f[2]>=thrust && f[5]>=r[22]*r[7] && advance-moved>=r[21];
                    back_push=contra?back_push+dt:0.;
                    // On a fresh confirming grip, friction may support torsion
                    // first, then shift to axial load as the fingers climb.
                    // Accept that ordering only within one staggered pawl interval.
                    // Neither actual nut angle nor shoulder force is available.
                    const double held_roll=std::abs(sensor.q[5]-twist_start)/rad;
                    constexpr double interval=360./(48.*2.);
                    // Two measured facts during the first staggered pawl interval:
                    // sustained torque, and outward motion above packet ambiguity.
                    if(held_roll<=interval+1.e-8){
                        early_resistance=f[5]>=r[7]?early_resistance+dt:0.;
                        if(r[23]>0. && early_resistance>=r[23])early_peak=true;
                        if(moved<=-2.*r[14]+1.e-8)early_retreat=true;
                    }
                    const bool short_test=tests>0 && tests+1>=r[18] && r[10]>0. &&
                       held_roll<=std::min(interval,r[10]) && advance<=r[14]+1.e-8;
                    initial_resistance=(short_test && f[5]>=r[22]*r[7])?initial_resistance+dt:0.;
                    if(r[23]>0. && initial_resistance>=r[23])opposed_at_start=true;
                    if(brake_start>=0. && moving>=brake_start+brake_time){
                        // Physical withdrawal is still contingent on a
                        // measured transfer. Finishing a ramp cannot prove it.
                        stop=true;recover=true;m[0]=6.;
                    }else if(loss>.12 || (brake_start<0.&&jam>=r[8])){
                        const bool reversing = advance-moved+1.e-8>=r[21] && f[2]>=r[13]+r[15];
                        // When a climb coincides with a persistent high load, the
                        // climb guard may stop a turn before its time test matures.
                        // The torque must still have coexisted with axial load.
                        const bool combination = r[21]>0. && loss>.12 && reversing &&
                                                   ((jam>.5*r[8] && f[5]>r[7]) || (r[23]>0. && back_push>=r[23]));
                        if(zone && short_test && opposed_at_start && reversing && loss>.12){
                            ++tests;torqued=true;stop=true;m[0]=8.;
                        }else if(zone && (jam>=r[8] || combination)){
                            tests++;
                            stop=true;
                            // Require two grips without resolved forward progress.
                            // The wrist may climb a little or slip a long way even
                            // though the nut has stopped. A repeated opposing force
                            // with measurable net retreat is sufficient to withdraw
                            // for inspection. It does not prove physical seating.
                            const bool opposed=jam>=r[8] && f[2]>=r[13]+r[15] && moved<=-r[14]+1e-8;
                            // A wrist may rise while the fingers slide and the
                            // ring still turns. Compare its measured retreat
                            // with the nominal lead of the measured wrist arc.
                            // Use this as a reason to probe again only, never
                            // to infer that the nut has reached a given depth.
                            const bool ambiguous=held_roll*7.62/360. > -moved+r[14]+1e-8;
                            const bool confirm=r[19]>0. ?
                                (probe && !ambiguous && advance<=r[14]+1e-8 && (reversing || opposed)) :
                                ((r[21]==0. || reversing) && (r[10]<=0. || held_roll<=r[10]));
                            if(tests>=r[18] && confirm){
                                torqued=true;m[0]=3.;
                            }
                            else {recover=true;m[0]=6.;}
                        }else if(loss>.12){
                            // The climb interrupted the ordinary jam timer. Use
                            // only two consecutive independently gripped, loaded
                            // strokes with no resolved advance and similar roll.
                            const bool qualified=(zone_original||zone_estimate) &&
                                early_peak && early_retreat && advance<=r[14]+1.e-8 &&
                                moved<=-r[21]+1.e-8;
                            stop=true;
                            if(qualified && last_climb && r[18]==2. &&
                               std::abs(held_roll-loss_angle)<=interval+1.e-8){
                                m[0]=9.;torqued=true;tests=2;
                            }else{recover=true;m[0]=4.;}
                            loss_angle=held_roll;last_climb=qualified;
                        }
                    }
                }else if(loss>.12){
                    recover=true;stop=true;m[0]=4.;
                }else if(stable>=r[8]){
                    // No diagnosis from torque alone: reject resistance well
                    // before a plausible advance. Never count open rewinds.
                    stop=true;
                    if(largest<r[11]){recover=true;m[0]=5.;}
                    else {torqued=true;m[0]=3.;}
                }
                if(stop&&rotation>0.){
                    const bool mature=zone_estimate||zone_original;
                    const bool arrested=advance<=r[14]+1.e-8 && moved<=-r[21]+1.e-8;
                    const bool loaded=mature && arrested && curve.supported(r[23]);
                    if(loaded)++reference.loaded_grips;else reference.loaded_grips=0;
                    if(torqued||loaded){
                        check.candidate=int(m[0]);torqued=false;check.decision=13;
                        recover=true;m[0]=6.;tests=loaded?1:0;
                    }
                }
            }else if(mode==5&&reg.active){
                // Keep the wrist still. Release is verified from the next samples.
                if(reg.quiet>=20.&&i+1>=(test.active?transfer_j::duration:.1)*p.sys.hz)stop=true;
            }else if(mode==5){
                const double off=test.active?(transfer_j::duration+.1*settle_blocks):0.;
                if(test.active && transition.drain){
                    // Stored radial energy is being removed at the source.
                    // Do no more torsional work. Track the encoded wrist.
                    for(int k:{2,5})a.goal[k]+=dt*(sensor.q[k]-a.goal[k]);
                    const bool small=std::abs(f[2]-reference.ref_f)<3.*reference.sf+.05 &&
                       std::abs(.001*f[5]-reference.ref_m)<3.*reference.sm &&
                       flexion::top(bridge.smooth)<bridge.band()&&flexion::low(bridge.smooth)>-bridge.band();
                    stable=small?stable+dt:0.;
                    if(stable>.24&&step-transition.trigger>int(.6*p.sys.hz)){m[0]=7.;stop=true;}
                }else if(test.active && age>=off && !test.violation){
                    // Synchronous transfer. On the rounded crown, pulling
                    // a squeezed pad up the bevel can increase the thrust.
                    // Reduce grip first. Track a small forward bias instead
                    // of stretching the position-loop spring through 5 mm.
                    const double u=smooth((age-off)/1.25);
                    const double target=(1.-u)*test.target+u*(reference.ref_f+.8);
                    const double drift=sensor.q[2]-a.goal[2];
                    const double v=std::clamp((f[2]-target)*.30+drift,-2.,2.);
                    const double safe=light_origin+.5;
                    const double speed=sensor.q[2]>safe?std::min(drift,v):v;
                    a.goal[2]=std::clamp(a.goal[2]+dt*speed,start[2]-1.,start[2]+last_unload[5]);
                    const double lag=(a.goal[5]-sensor.q[5])/rad;
                    // Replace lost axial assistance with a forward moment
                    // at the nominal screw lead. Do not deliberately reverse.
                    const double pitch_slope=.00762/(2.*M_PI*.020);
                    const double raising=.020*(tripod::mu+pitch_slope)/(1.-tripod::mu*pitch_slope);
                    const double axial=std::max(0.,f[2]-reference.ref_f);
                    const double bias=std::max(.050,6.*reference.sm)+raising*std::max(0.,test.settled.f-axial);
                    const double motion=std::clamp((1000.*(reference.ref_m+bias)-f[5])*.025+lag,0.,last_unload[9]);
                    a.goal[5]=std::max(start[5]-rad*test.room,a.goal[5]-dt*rad*motion);
                    const double measured=f[2]-reference.ref_f;
                    stable=(std::abs(measured-.8)<=1.0 && f[5]*.001-reference.ref_m>3.*reference.sm)?stable+dt:0.;
                    // The fixed low-load window, not elapsed time, latches transfer.
                }else if(test.active && age<off && !test.violation){
                    // Retain the same finger setpoints. No inward motion
                    // beyond the height of the ordinary braked grasp.
                    // Once the normal moving sample has ended,
                    // remove assisted thrust above the friction-free axial
                    // component of the three nominal chamfer contacts.
                    const double follow=.55*std::tan(.29)/(.001*tripod::radius*tripod::mu);
                    const double finish=changed_support?std::min(test.target,reference.ref_f+follow):test.target;
                    const double scale=smooth((age-1.5)/(transfer_j::move_s-1.5));
                    const double demand=test.target+scale*(finish-test.target);
                    if(age>=transfer_j::move_s)test.target=finish;
                    const double v=std::clamp((f[2]-demand)*r[3],-r[4],r[4]);
                    a.goal[2]=std::clamp(a.goal[2]+dt*v,start[2],start[2]+r[5]);
                    test.travel=test.command(age);
                    a.goal[5]=start[5]-test.travel*rad;
                }else{
                    const double v=std::clamp((f[2]-r[2])*r[3],-r[4],r[4]);
                    // Cross from the ordinary regrasp unload to the existing
                    // final-release travel only under independently observed
                    // load. A software setpoint may be stored in the compliant
                    // drive while the wrist itself has barely moved.
                    const double used=a.goal[2]-start[2];
                    const bool thrust_present=f[2]-reference.ref_f>3.*reference.sf;
                    const bool excess=used>=r[5]-1.e-9 && sensor.q[2]-held_start<r[5];
                    if(test.active && !yielding && excess && thrust_present && v>0. &&
                       last_unload[5]>r[5] && test.measure(reference.sf,reference.sm,bridge.band()).observable){
                        yielding=true;
                        N+=int(std::ceil(((last_unload[5]-r[5])/r[4]+4.*.045)/dt));
                    }
                    double range=r[5];
                    if(yielding)range=(thrust_present && sensor.q[2]-held_start<r[5])?
                        last_unload[5]:std::max(used,r[5]);
                    a.goal[2]=std::clamp(a.goal[2]+dt*v,start[2],start[2]+range);
                    if(release.armed && (r[7]>0. || test.active) && !test.violation){
                        const auto* hold=r[7]>0.?r:last_unload;
                        const double lag=(a.goal[5]-sensor.q[5])/rad;
                        const double forward=std::clamp((hold[7]-f[5])*hold[8]+lag,0.,hold[9]);
                        const double limit=std::min(test.room,hold[10]);
                        a.goal[5]=max(start[5]-rad*limit,a.goal[5]-rad*dt*forward);
                    }
                    stable=(std::abs(f[2]-r[2])<=r[6])?stable+dt:0.;
                    if(stable>=.15&&age>=off+.25){m[0]=7.;stop=true;}
                }
            }else if(mode!=0)throw std::runtime_error("unknown action");
            // The joint servo adds a unit-rate position correction. Remove
            // this contribution before applying lateral impedance. A fixed
            // unloaded centre confines motion across regrips. During support
            // a shear reaction must not store an internal twisting couple.
            if(reg.anchored&&!reg.active&&((mode==6&&support)||(mode==5&&test.active))){
                for(int k=0;k<2;k++){
                    const double actual=reg.model.free_xy[k];
                    const double track=reg.anchor[k]+reg.adjust[k]-actual;
                    const double shear=f[k]-reg.model.rest[k];
                    const double speed=actual-a.goal[k]+2.*track+.45*shear;
                    a.goal[k]+=dt*std::clamp(speed,-4.,4.);
                }
            }
            if(mode==6&&reg.anchored&&!support&&!reg.active){
                for(int k=0;k<2;k++){
                    const double dx=reg.anchor[k]+reg.adjust[k]-a.goal[k];
                    const double track=reg.anchor[k]+reg.adjust[k]-reg.model.free_xy[k];
                    a.goal[k]+=dt*std::clamp(1.8*dx+2.*track,-1.5,1.5);
                }
            }
            if(delivered){
                // Only freeze the programmed squeeze profile at its dwell.
                // Physical time and all sensor and safety timers keep running.
                const double grip_age=(mode==5&&test.active&&age>=transfer_j::duration)?
                           std::max(transfer_j::duration,age-.1*settle_blocks):age;
                tripod::Sample rcv{double(step),double(j),double(mode),grip_age,double(daq.frame),
                    double(zero_window&&age>=r[1]-.125),double(mode==5&&test.active?(transition.drain?2:1):0),
                    double(close&&(mode==6||(mode==0&&j==release.station+1))),double(mark.high),double(bridge.bad||tripod::saturated(daq.digital)),
                    finger_packet,bridge.raw,bridge.smooth,previous_command,a.digits,sensor.q,a.low,channel.offset};
                load_report=reg.update(rcv);
                guards.write((const char*)&rcv,sizeof(rcv));
                guards.write((const char*)&load_report,sizeof(load_report));
                a.digits=load_report.act;
                if(load_report.event){
                    events<<step<<','<<j<<','<<load_report.event<<','<<tripod::max3(load_report.result)
                        <<','<<tripod::max3(load_report.risk)<<','<<flexion::top(bridge.smooth)
                        <<','<<reg.active<<','<<reg.quiet<<'\n';
                    events.flush();
                }
                if(reg.active){
                    release.armed=false;redistributed=true;torqued=false;
                    if(mode==5)test.violation=true;
                    if(mode==6){
                        stop=true;recover=true;last_climb=false;tests=0;m[0]=6.;
                        overload<<j<<','<<step<<','<<d->time<<','<<flexion::low(bridge.smooth)<<','
                            <<flexion::top(bridge.smooth)<<','<<bridge.band()<<'\n';
                        overload.flush();
                    }
                    if(approach_guard){
                        denied=true;
                        N=planned_steps+p.sys.hz;
                        if(reg.quiet>=20.){m[0]=6.;stop=true;}
                    }
                }
            }
            ledger.observe(p,f,j==count-1&&i>=N-3*p.sys.hz);
            if(step%(8*subdiv)==0)ledger.tick(j,d->time,sensor.q,sensor.measured,f,a.goal,a.digits);
            if(mode==2||mode==4||mode==6||delivered)for(int k=0;k<3;k++)d->ctrl[8+k]=a.digits[k];
            if(mode!=0){
                const double blend=spread?smooth(age/(.5*r[1])):j>5?1.:0.;
                auto target=channel.command(a.goal,blend);
                if(!p.servo.update(d->ctrl,target))throw std::runtime_error("arm travel");
            }
            m[2]=age;m[3]=-((p.socket_inv*p.body).p[2]);m[4]=d->qpos[28];m[5]=d->qpos[29]/rad;
            m[6]=max(m[6],p.row[THREAD].normal);m[7]=max(m[7],p.row[STOP].normal);
            m[8]=max(m[8],p.row[NUT].normal);m[9]=max(m[9],p.row[GUIDE].normal);
            m[10]=max(m[10],p.row[ITEM].normal);m[11]=min(m[11],p.mesh.min_d);
            m[12]=min(m[12],p.row[GUIDE].gap);m[13]=min(m[13],p.row[NUT].gap);
            m[14]=max(m[14],std::abs(f[2]));m[15]=max(m[15],std::abs(f[5]));
            if(i==0||step%(stride*subdiv)==0||i==N-1||stop)rec.write(p,j,mode,age,a,sensor);
            if(i%p.sys.hz==0)rec.out.flush();
            if(hit.proper>0. && p.mesh.min_d>1.e-7)
                throw std::runtime_error("thread witness mismatch");
            if(p.mesh.min_d<= -p.mesh.lookup_depth)throw std::runtime_error("unresolved thread penetration");
            if(stop)break;
        }
        if(mode==12){
            if(mark.phase!=4. && !mark.reject)mark.reject=4.;
            marks<<j<<','<<step<<','<<(!mark.reject)<<','<<mark.count<<','<<mark.origin<<','<<mark.depth<<','
                 <<mark.advance<<','<<mark.increment<<','<<mark.quality<<','<<mark.minB<<','<<mark.dispersal<<','
                 <<mark.samples<<','<<mark.maxpress<<','<<mark.travel<<','<<mark.chosen<<','<<mark.high<<','<<mark.reject<<'\n';
            marks.flush();
        }
        if(mode==6){
            // Only an articulated forward stroke under sustained measured
            // thrust and resistance can arm the next hands-off inspection.
            early_brake=curve.local() && curve.supported(r[23]);
            release.station=j;
            release.armed=!redistributed&&close&&rotation>0.&&(zone_original||zone_estimate)&&
                curve.supported(r[23]) && curve.maximum>.500+3.*reference.sm &&
                clamp.high.n>=24 && clamp.high.torque>r[7]*.001+3.*reference.sm &&
                clamp.high.axial>r[19]+3.*reference.sf;
            // At the final allowed grip use the existing terminal opening
            // for inspection. If it fails, do not continue to withdrawal.
            // Terminal local inspection runs independently of withdrawal.
        }
        if(mode==5 && release.station>=0){
            const auto u=test.measure(reference.sf,reference.sm,bridge.band());
            transfer_log<<j<<','<<release.station<<','<<step<<','<<test.active<<','<<u.observable<<','<<test.violation
                <<','<<test.travel<<','<<(start[5]-a.goal[5])/rad<<','<<test.room<<','<<test.target
                <<','<<test.start-test.settled.q<<','<<test.work<<','<<test.moving.f<<','<<test.moving.m
                <<','<<test.settled.f<<','<<test.settled.m<<','
                <<std::min(flexion::low(test.moving.B),flexion::low(test.settled.B))<<','<<u.lever<<','<<u.spread
                <<','<<u.excess<<','<<u.positive<<','<<yielding<<','<<a.goal[2]-start[2]<<','<<sensor.q[2]-held_start<<'\n';
            transfer_log.flush();
        }
        if(open_test){
            if(release.station<0)throw std::runtime_error("missing grasp observation");
            const auto u=clamp.decide(provisional,release,bridge,reference.sf,reference.sm);
            // Repeated proof compares work over a known positive motion.
            // It is applicable only following one positive transfer vetoed
            // for imbalance, not an alternate scalar threshold on all tests.
            const double band=bridge.band();
            const bool robust=reserve_guard.eligible(band);
            const double joint=3.*tripod::mu*.001*tripod::radius*
                 std::max(0.,tripod::avg(reserve_guard.mean)-band)/.120;
            const auto& proof=clamp.challenge;
            const bool work=high_work();
            const bool valid=release.armed && u.observable && u.transfer && u.stable &&
                 u.quiet && !bridge.bad && !reg.active && !proof.violation;
            const bool retest=confirm_once;
            // When the brake lever crosses its mechanical reference
            // but not its uncertainty margin, require a separate loaded
            // motion and positive-work test before allowing withdrawal.
            const bool nominal=u.lever>transfer_j::reverse_arm;
            // Both measurements may be supported by the *external*
            // axial servo. Require one witness beyond the forward screw
            // scale unless an independent motion/work path is present.
            constexpr double tangent=.00762/(2.*M_PI*.020);
            constexpr double raising=.020*(tripod::mu+tangent)/(1.-tripod::mu*tangent);
            const bool assisted_brake=u.lever-u.spread<=1000.*raising;
            const bool assisted_return=transition.moment-3.*reference.sm<=
                                raising*(std::abs(transition.force)+3.*reference.sf);
            // 0.500 Nm is the existing dry detent comparison.
            // This only guards the affirmative brake branch. It cannot
            // replace the 0.55 Nm grasp reserve or the strict work path.
            const double detent=.500+3.*reference.sm;
            const double excursion=std::max(0.,proof.start-proof.settled.q)+.20;
            const bool beyond_detent=early_brake && proof.moving.m>detent &&
                  proof.work>detent*excursion*rad && clamp.high.torque>detent;
            const bool altered_probe=challenge_support;
            const double reduction=altered_probe?prior_support-proof.settled.f:0.;
            const bool different=altered_probe && changed_support && retest &&
                    reduction>3.*std::hypot(prior_noise,reference.sf);
            const bool ambiguous=valid && robust && u.positive && !beyond_detent &&
                                 assisted_brake && assisted_return;
            const bool ok=release.passed=valid && robust && !ambiguous && (!altered_probe || different) &&
                                 (u.positive || ((retest || nominal) && work));
            // If the moving probe did work but no clean release evidence
            // followed, change support on the next qualification only.
            // This request cannot, by itself, grant withdrawal.
            next_supported_test=(valid && robust && work && !ok && !changed_support) ||
                                 (ambiguous && !retest);
            const bool weak=u.accepted && !robust;
            confirm_once=!retest && (ambiguous || (weak && joint>=.55)) && valid && j<count-10;
            reject_traction=(retest && !ok)||((weak||ambiguous)&&!confirm_once);
            challenge_support=ambiguous && confirm_once;
            prior_support=proof.settled.f;prior_noise=reference.sf;
            vote<<release.station<<','<<step<<','<<valid<<','<<retest<<','<<robust<<','<<joint
                <<','<<reserve_guard.balanced(band)<<','<<early_brake<<','<<work<<','<<u.accepted
                <<','<<confirm_once<<','<<reject_traction<<','<<ok<<','<<reversed_sectors<<','<<changed_support
                <<','<<extra_settle<<','<<next_supported_test<<','<<beyond_detent<<','<<ambiguous
                <<','<<altered_probe<<','<<different<<','<<reduction<<'\n';
            vote.flush();
            uncertain=u.pause&&!reg.active;
            const auto& h=release.early;const auto& b=release.late;
            proof_state<<j<<','<<release.station<<','<<test.active<<','<<release.armed<<','<<clamp.high.axial<<','<<clamp.high.torque
                       <<','<<clamp.unloaded.axial<<','<<clamp.unloaded.torque<<','<<u.observable<<','<<u.transfer
                       <<','<<u.lever<<','<<u.spread<<','<<u.excess<<','<<u.positive<<','<<u.stable
                       <<','<<u.quiet<<','<<ok<<','<<u.pause<<','<<h.f<<','<<b.f<<','<<h.m<<','<<b.m<<','
                       <<std::max(h.maxerr,b.maxerr)<<','<<flexion::low(clamp.opened.B)<<','
                       <<flexion::top(h.ab)<<','<<flexion::top(b.ab)<<','<<bridge.band()<<'\n';
            proof_state.flush();
            if(ok)torqued=true;
            else if(j>=count-10)torqued=false;
        }
        if(zero_window){
            reference.commit();
            if(!bridge.ready || (reference.opened && flexion::top(bridge.smooth)<.13
                  && flexion::low(bridge.smooth)>-.13))bridge.tare();
            else{bridge.n=0;bridge.ss={};bridge.mean0={};}
        }
        rec.out.flush();
        ledger.phase.output(j,mode,ledger.log);
        if(j==count-1&&ledger.end.n)ledger.end.output(-1,mode,ledger.log);
        ledger.log.flush();
        if(open_test && reg.active){
            if(reg.quiet<20. || (reg.reconfigure(mark.advance) && !release.passed))
                denied=true;
        }
        if(denied)
            throw std::runtime_error(reg.quiet>=20.?"guard released":"release not verified");
        if(reject_traction && open_test)
            throw std::runtime_error("insufficient grip reserve");
        if(abort_clear && open_test)
            throw std::runtime_error("no thread acquisition");
        if(mode==1) {
            m[19]=start[2]-a.goal[2];

        }
        if(mode==6){
            if(!check.candidate)reference.repeat=false;
            constexpr double slope=.00762/(2.*M_PI*.020);
            constexpr double lift=.020*(tripod::mu+slope)/(1.-tripod::mu*slope);
            const double support_bound=lift*(std::abs(inputs.force-reference.ref_f)+3.*reference.sf);
            loaded_drag=rotation>0. && inputs.n>=24 && inputs.wrist()>2.*across::tooth &&
                   inputs.moment-reference.ref_m>.500+3.*reference.sm+support_bound;
            // Only learn on completed forward strokes with angular travel
            // established beyond one tooth after accounting for uncertainty.
            if(m[0]==0.&&rotation>0.&&inputs.unresolved_motion()&&inputs.wrist()>2.*across::tooth)
                reference.learn(curve.maximum);
            if(m[0]!=4.)last_climb=false;
            if(!recover && rotation>=0.)gain_z+=held_start-sensor.q[2];
            if(m[0]!=4. && rotation>=0.)sweep+=rotation;
            if(check.active || (check.ran && a.digits!=check.grip))throw std::runtime_error("proof incomplete");
            const auto endpoint=across::Packet::from(sensor.q,a.low);
            const double proof_angle=check.ran?inputs.last.roll-endpoint.roll:0.;
            if(use_feed){
                if(rotation<0.)reverse=backoff.resolve(inputs.feed(),.001*trial.white_moment,trial.quant);
                history.close_turn(inputs,rotation-check.pulse,m[0]!=4.&&rotation>=0.,r[16],r[17],proof_angle,reverse);
                motion.finish(history.last_angle,inputs.wrist(),rotation);
                history.at_stop=endpoint;
                if(rotation<0.){
                    ++reversed_sectors;
                    // Losing the ratchet periodicity alone may be noise.
                    // Require a resolved wrist motion AND abnormal resistance.
                    // Allow at most one more sector, with the usual open rewind.
                    repeat_backoff=reversed_sectors==1 && !reg.active && !bridge.bad &&
                         inputs.n>=24 && inputs.wrist()<-2.*across::tooth &&
                         reverse.mode==2 && reference.ref_m-inputs.moment >
                         .500+3.*reference.sm+support_bound;
                }
            }
            if(sample_height)return_z=z_reference-(use_feed?history.center(0.):std::min(r[16],sweep*7.62/360.));
            if(!recover&&!torqued)tests=0;
            // Preserve the newly established alignment. A completed
            // wrist sweep is NOT evidence of nut progress. This only
            // permits a return over the same sector, never withdrawal.
            if(rotation<0. && !repeat_backoff && !reg.active && !bridge.bad &&
               inputs.wrist()<-2.*across::tooth && std::abs(rotation-r[2])<1.e-6){
                for(int u=j+2;u<count-10;u++)if(table[u*COL]==6.){
                    if(std::abs(table[u*COL+2]+rotation)<1.e-6)retained=j;
                    break;
                }
            }
            m[16]=rotation;m[17]=sweep;m[18]=advance;m[19]=held_start-sensor.q[2];
            m[20]=z_origin-held_start+advance;m[21]=jam;m[22]=tests;m[23]=return_z;
            if(guarded&&rotation>0. && m[0]==4. && m[20]<r[11] && m[18]<=r[14]+1.e-8 && m[19]<=-r[14]){
                int consecutive=1;bool prior_reverse=false,streak=true;
                for(int k=j-1;k>0 && consecutive>0;--k)if(table[k*COL]==6.){
                    const auto v=out+k*COL;
                    if(v[16]<0.){prior_reverse=true;break;}
                    if(streak && v[0]==4. && v[18]<=r[14]+1.e-8 && v[19]<=-r[14])++consecutive;
                    else streak=false;
                }
                if(!existing && prior_reverse&&consecutive>=2)abort_clear=true;
            }
        }
        // Update the coast estimate BEFORE any opening or rewind. Only the
        // post-turn 0.25 s wait of an ordinary regrasp is admissible here.
        double gap_angle=0.;
        bool coasting=use_feed&&history.pending&&operation==0&&j>0&&table[COL*(j-1)]==6.;
        if(coasting){
            gap_angle=history.coast(across::Packet::from(sensor.q,a.low));
            if(sample_height)return_z=z_reference-history.center(0.);
        }
        if(mode==6||coasting){
            const auto endpoint=across::Packet::from(sensor.q,a.low);
            const double extra=check.ran?inputs.last.roll-endpoint.roll:0.;
            decision_log<<j<<','<<(coasting?"coast":"turn")<<','<<options<<','<<step<<','<<inputs.n
             <<','<<inputs.wrist()<<','<<inputs.feed()<<','<<inputs.force<<','<<inputs.moment
             <<','<<(coasting?0.:history.last_angle)<<','<<(coasting?0.:history.last_sd)<<','<<gap_angle
             <<','<<history.mean<<','<<history.spread()<<','<<history.anchor<<','<<sweep<<','<<z_reference-return_z
             <<','<<rotation<<','<<check.candidate<<','<<check.start_step<<','<<check.end_step<<','<<check.decision
             <<','<<check.pulse<<','<<extra<<','<<(coasting?0.:history.probe_radius)
             <<','<<check.initial.force<<','<<check.loose.p.force<<','<<check.recovered.p.force<<','<<check.after.p.force
             <<','<<check.loose.p.moment<<','<<check.recovered.p.moment<<','<<check.after.p.moment
             <<','<<(check.ran?check.peak:0.)<<','<<check.best_against<<','<<check.remain<<','<<check.motion
             <<','<<m[0]<<','<<zone_estimate<<','<<zone_original<<','<<(check.ran?.25*check.level:0.)<<','<<check.clock
             <<','<<history.path*across::lead<<','<<history.path_sd()*across::lead
             <<','<<reverse.mode<<','<<reverse.all.ratio<<','<<reverse.left.ratio<<','<<reverse.right.ratio<<','<<reverse.all.reduction
             <<','<<reverse.all.runner<<','<<reverse.all.rms<<','<<reverse.z<<','<<reverse.zu<<'\n';
            decision_log.flush();
            if(mode==6){
                locklog<<j<<','<<operation<<','<<step<<','<<check.candidate<<','<<check.decision<<','
                  <<zone_estimate<<','<<zone_original<<','<<reference.loaded_grips<<','<<curve.onset<<','
                  <<curve.strength<<','<<curve.dominant/240.<<','<<reference.ref_f<<','<<reference.ref_m
                  <<','<<reference.sf<<','<<reference.sm<<','<<check.start_step<<','<<check.end_step
                  <<','<<check.test.free.force<<','<<check.test.free.torque<<','<<check.test.driven.force
                  <<','<<check.test.driven.torque<<','<<check.test.last.force<<','<<check.test.last.torque
                  <<','<<check.response<<','<<check.motion<<','<<check.slide<<','<<check.remain<<','<<check.min_gap<<','<<m[0]
                  <<','<<thrust<<','<<check.test.light.force<<','<<check.test.light.torque<<','<<advance
                  <<','<<confirming<<','<<(torqued?2:(reference.repeat?1:0))<<','<<check.test.start.force<<','<<check.test.start.torque
                  <<','<<curve.early_retreat<<','<<running<<','<<curve.maximum
                  <<','<<(curve.maximum-running-3.*std::hypot(run_noise,reference.sm))
                  <<','<<n_running<<','<<reference.opened<<','<<check.test.return_time<<','<<check.test.quiet
                  <<','<<check.test.light.n<<','<<past_excess<<','<<past_estimate<<','<<run_noise<<','<<check.raw_slide<<','<<check.target_slide<<'\n';
                locklog.flush();sense.flush();
            }
        }
        if(mode==12&&mark.reject)throw std::runtime_error("rim unconfirmed");
        if(uncertain)throw std::runtime_error("transfer inconclusive");
        if(mode==1&&m[0]==0.)throw std::runtime_error("no handoff");
        if(!verbose && (mode==1 || mode==6)){
            const char* what=mode==1?"交接":(r[2]<0.?"反转复探":"正向旋进");
            std::cerr<<what<<"  阶段 "<<j<<"，事后量得本体深度 "
                     <<std::round(m[3]*100.)/100.<<" mm";
            if(mode==6)std::cerr<<"，腕部指令 "<<std::round(m[16]*10.)/10.<<"°";
            std::cerr<<"，模拟时刻 "<<std::round(d->time*10.)/10.<<" s\n";
        }
        if(verbose)std::cerr<<"stage "<<j<<" elapsed "<<d->time<<" body "<<m[3]<<" play "<<m[4]<<" spin "<<m[5]<<" wall "<<std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count()<<"\n";
    }
    if(torqued)release_witness.save(log,reference);
    if(engaged&&!torqued)throw std::runtime_error("rotation exhausted");
    if(verbose)std::cerr<<"pilot_pairs "<<p.filter.pass<<" separated "<<p.filter.hit<<"\n";
    if(verbose)std::cerr<<"mesh calls "<<p.mesh.samples<<" rebuild "<<p.mesh.builds<<" pair "<<p.mesh.pair_time<<" calc "<<p.mesh.scan_time<<" count "<<p.mesh.tested<<'\n';
}
}
extern "C" int screw(mjModel* m,mjData* d,mjModel* k,mjData* enc,double* wire,const char* line,
    const float* noise,int number,const double* seq,int count,double* output,int stride,const char* trace,
    const char* mesh,int fast,int insert,int at,const char* source,int options,const double* steering,char* message){
    try{
      using namespace mating;
      Plant p(m,d,k,enc,wire,mesh);p.insert=insert;
      Trial item(line);
      std::vector<float> residual(noise,noise+number);
      execute(p,item,residual,seq,count,output,stride,trace,fast,at,source,mesh,options,steering);
      return 0;
    }catch(std::exception& e){
      std::snprintf(message,512,"%s",e.what());return -1;
    }
}
