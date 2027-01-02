using ViewFn=int(*)(const double*,double,int,double);
static thread_local ViewFn choose_view=nullptr;
extern "C" void install_view(ViewFn f){choose_view=f;}
using DepthFn=int(*)(const double*,const double*,const double*,const double*,int,double);
static thread_local DepthFn depth_camera=nullptr;
using BandFn=double(*)(const double*,const double*,const double*,const double*,int,double);
static thread_local BandFn band_view=nullptr;
extern "C" void install_band(BandFn f){band_view=f;}
extern "C" void install_depth(DepthFn f){depth_camera=f;}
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
        // Nominal grip allocation only. Traction cannot be inferred
        // from bridge moments. Confirm it with the measured stroke.
        // No digit can be credited for more than the other two combined.
        const double weak=tripod::min3(mean)-band;
        if(weak<=0.)return 0.;
        const double available=3.*(tripod::avg(mean)-band);
        const double largest=tripod::max3(mean)-band;
        const double spread=std::min(available,2.*(available-largest));
        return tripod::mu*(.001*tripod::radius)*spread/.120;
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
    // Samples of resisted torque while driving, not the commanded
    // angle or any internal contact quantity. Do not carry a peak into
    // the next grip or splice the two windows across their pause.
    // One torque window. Compensate the control filter delay only if
    // the command and the encoder both demonstrate forward motion over
    // 24 packets (two angular ticks). Otherwise retain the quiet estimate.
    // Both channels are from the same already delivered wrist transducer.
    struct LoadTest {
        double m[12]{},raw[12]{},roll[24]{},goal[24]{};
        double sum=0.,measured=0.,crest=0.;
        int n=0;
        void sample(double quiet,double input,double actual,double target){
            sum+=quiet-m[n%12];m[n%12]=quiet;
            measured+=input-raw[n%12];raw[n%12]=input;
            roll[n%24]=actual;goal[n%24]=target;
            ++n;
            const bool forward=n>=24 &&
                std::min(roll[n%24]-actual,goal[n%24]-target)>=.20-1.e-8;
            if(n>=12)crest=std::max(crest,(forward?measured:sum)/12.);
        }
    };
    LoadTest approach_window{},pulse_window{};
    double planned_extent=0.;
    constexpr double fixture_reference=1.676000;
    std::ofstream vote(std::string(log)+".qualification");
    vote.exceptions(std::ios::badbit|std::ios::failbit);
    vote<<"turn,step,condition,prior,eligible,total_capacity,balanced_capacity,early,above_work,old_vote,retry,stop,current,reverse_count,reduce_support,settle_blocks,request_support,beyond_detent,ambiguous,pressure_test,observed_decrease,delta_load_N,approach_peak_Nm,pulse_peak_Nm,required_Nm,actual_work_J,required_J,moving_Nm,reference_Nm,extent_deg,approach_n,challenge_n\n"<<std::setprecision(16);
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
    int extra_settle=0;
    bool reverse_next=false,reverse_done=false,loaded_drag=false;
    GripReserve reserve_guard{};
    // Grip memory is consumed during the open return. Nothing from a
    // preceding action is needed after the next main drive has begun.
    struct LastGrip {
        double wrist=0.;
        bool useful=false,lost=false;
        int positive=0,falling=0,probe_ticks=0;
        double support_from=0.,span_max=0.,last_roll=0.;
        bool sampled_roll=false;
        // One land pitch with allowance for both 0.10 deg encoder readings.
        bool reliable()const{return span_max>=(1.98+.20)*rad-1.e-10;}
        void probe(const tripod::Estimate& e,double roll,double torque,
                   double service,double noise){
            bool available=torque>service;
            for(int i=0;i<3;++i)
                available=available && e.side[i]-tripod::mu*e.normal[i]>noise;
            probe_ticks=available?probe_ticks+1:0;
            if(probe_ticks>=24){wrist=roll;useful=true;}
        }
        void sample(const tripod::Estimate& e,double roll,double observed,
                    double service,double noise,bool met,
                    double recent,int& coherent,bool& renew){
            bool share=true;
            for(int i=0;i<3;++i)
                share=share && e.side[i]>tripod::mu*e.normal[i]+noise;
            positive=share && observed>service?positive+1:0;
            coherent=share?coherent+1:0;
            if(positive>=24)renew=false;
            if(positive==1)support_from=roll;
            if(positive>=24)span_max=std::max(span_max,support_from-roll);
            last_roll=roll;sampled_roll=true;
            if(positive>=24 && !lost){
                wrist=roll;useful=true;
            }
            // A high resistance on one pad is not a three-point hold.
            const double cone=.001*3.*tripod::mu*tripod::radius*tripod::avg(e.normal);
            falling=useful && observed<std::max(cone,service)?falling+1:0;
            if(falling>=24 && !met){
                // The two sensor paths have different response times.
                // Hold still while verifying a recent torque recovery.
                if(!lost && recent>std::max(cone,service))renew=true;
                else lost=true;
            }
            // After an established purchase a complete pitch without
            // three-pad support ends this attempt. Do not authorize an
            // opening from a brief motion or reuse the prior proof.
            if(useful && reliable() && !met && wrist-roll>=(1.98+.20)*rad)
                lost=true;
        }
    } touch;
    bool early_brake=false,abort_clear=false;
    for(int i=0;i<count;i++){
        const auto* action=table+i*COL;
        if(int(action[0])==10)final_escape=action[4];
    }
    auto& [step,torqued,engaged,largest,recover,grasp_pose,gain_z,z_origin,z_reference,
           sweep,return_z,tests,sample_height,recent,recorded,open_twist,lifted,last_climb,loss_angle,history,reference,reg,mark]=memory;
    a.dt=1./240.;

    auto required_moment=[&](){return fixture_reference+3.*std::hypot(reference.sm,reference.sm);};
    auto attained=[&](){return std::max(approach_window.crest,pulse_window.crest)>required_moment();};
    auto service=[&](){return last_unload[7]*.001+3.*reference.sm;};
    auto required_work=[&](){
        const auto& p=clamp.challenge;
        return service()*(std::max(0.,p.start-p.settled.q)+.20)*rad;
    };
    auto high_work=[&](){
        const auto& proof=clamp.challenge;
        // Compare work over the actual stroke with the service load
        // integrated over measured angle plus encoder uncertainty.
        // The moving window must still be observable above noise.
        return proof.active && proof.moving.m>3.*reference.sm &&
               proof.work>required_work();
    };
    if(at<0||at>=count)throw std::runtime_error("action out of range");
    if(at)Station(source,true).visit(at,p,memory,a,sensor,wrist,out,daq,bridge,release,clamp,motion);
    // The handoff can be earlier or later than the nominal free motion.
    // Save only the increment of the requested trajectory here. It is
    // never reconstructed from actual shell depth or from a contact flag.

    std::ofstream decisions(std::string(log)+".regrasp");
    decisions<<"open,turn,original,repeat,valid,balanced,work,ambiguous,views,release\n";
    int views=-2;
    // At most one unconsumed sector observation. Relative angle of
    // the coupling collar, known only modulo its eight scallops.
    double collar_observation=0.;
    bool collar_visible=false;
    bool positive_gap=false;
    std::ofstream gap_log(std::string(log)+".gap");
    gap_log<<"open,reacquire,repeated,clear,alarm,reliable,work,permit"<<std::endl;
    int shoulder=-1;
    double advance_lift=0.;
    bool axial_relief=false;
    if(at && table[at*COL]==6. && mark.high && mark.bearing && (mark.chosen==26.6||mark.chosen==27.8000))shoulder=at;
    std::ofstream pairs(std::string(log)+".pair");
    pairs<<"open,turn,step,moving,stationary,prior_work,work,ok,regular,opposite,permission"<<std::setprecision(16)<<std::endl;
    double moving_estimate=0.;
    std::ofstream loaded(std::string(log)+".shoulder");
    loaded<<"measure,tick,advance,increment,mean_spread_mm,old,new"<<std::setprecision(16)<<std::endl;
    // One continuous, sensed maneuver per grasp.
    for(int j=at;j<count;j++){
        // The axial registration has finished before the next closure.
        // No high grip is entered while in backoff or guard recovery.
        if(shoulder>=0 && j==shoulder-2){
            if(!mark.high || (mark.chosen!=26.6 && mark.chosen!=27.8000) || reverse_next || !mark.bearing || reg.off_crown)
                throw std::runtime_error("invalid open regrasp");
        }
        const bool flat=shoulder>=0 && j>=shoulder-2 && j<=shoulder+5;
        tripod::flat_finish=flat;
        tripod::fresh_proof=false;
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
            // A queued rewind and the next operating load share a
            // direction decision. Use the newest already observed turn.
            bool feeding=false;
            for(int k=j-1;k>=0;k--)if(table[k*COL]==6.){
                const auto* prev=out+k*COL;
                feeding=prev[16]>0. && prev[0]==0. && prev[19]>=.35 && !loaded_drag;
                break;
            }
            reverse_next=!feeding && mark.count>=2. && mark.advance<1.+.35 && mark.stalled>0. &&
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
        std::array<double,COL> engage{};
        const bool no_purchase=!mark.bearing && mark.count>=2. && !mark.reject &&
                mark.advance<=trial.quant && !reverse_done && !reg.active && !bridge.bad &&
                reference.opened && std::abs(reference.ref_f)<3.*reference.sf;
        if(mode==6 && (!engaged || no_purchase) && r[2]>0. && channel.valid && steering[0]==1.){
            const auto* data=p.servo.m;
            const double* bound=data->numeric_data+data->numeric_adr[mj_name2id(data,mjOBJ_NUMERIC,"soft_rad")];
            const double q7=p.servo.enc->qpos[6];
            const double available=std::min(28.+(a.goal[5]-channel.center)/rad,
                                            (bound[13]-q7)/rad-4.);
            if(available>r[2]){
                std::copy_n(r,COL,engage.begin());
                engage[1]*=available/r[2];
                engage[2]=available;
                r=engage.data();N=std::lround(r[1]/dt);
            }
        }
        std::array<double,COL> bounded{};
        if(mode==6 && engaged && r[2]>0. && channel.valid){
            const auto* arm=p.servo.m;
            const auto* soft=arm->numeric_data+arm->numeric_adr[mj_name2id(arm,mjOBJ_NUMERIC,"soft_rad")];
            const double motor=(soft[13]-p.servo.enc->qpos[6])/rad-4.;
            const double edge=steering[0]==2.?.5*table[j*COL+2]:28.;
            const double available=std::min(motor,edge+(a.goal[5]-channel.center)/rad);
            if(available<r[2]-1.e-8){
                if(available<=last_unload[10])throw std::runtime_error("insufficient measured stroke");
                std::copy_n(r,COL,bounded.begin());
                bounded[1]*=available/r[2];bounded[2]=available;r=bounded.data();N=std::lround(r[1]/dt);
            }
        }
        std::array<double,COL> working{};
        if(mode==6 && r[2]>0. && flat && clamp.challenge.active &&
           !clamp.challenge.violation && clamp.challenge.moving.n==180 &&
           clamp.challenge.moving.m>3.*reference.sm){
            const double extent=std::min(r[2],12.+last_unload[10]);
            std::copy_n(r,COL,working.begin());
            working[1]*=std::sqrt(extent/r[2]);working[2]=extent;
            r=working.data();N=std::lround(r[1]/dt);
        }
        std::array<double,COL> paced{};
        if(mode==6 && r[2]>0. && reg.retrying && !mark.high &&
           mark.bearing && !flat && mark.chosen==tripod::barrel){
            const double slow=1.875*transfer_j::stroke/transfer_j::move_s;
            std::copy_n(r,COL,paced.begin());
            paced[1]=std::max(r[1],1.875*r[2]/slow);
            r=paced.data();N=std::lround(r[1]/dt);
        }
        if(mode==6 && flat && r[2]>0.){
            const double pace=1.875*transfer_j::stroke/transfer_j::move_s;
            std::copy_n(r,COL,paced.begin());
            paced[1]=std::max(r[1],(r[2]-last_unload[10])/pace+transfer_j::move_s);
            r=paced.data();N=std::lround(r[1]/dt);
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
        // Three pads and eight repeating sectors form a 15-degree
        // opportunity to change the loaded face. Compare against unresolved
        // *wrist* travel, not physical ring motion. A full sector is a
        // pressure-selection scale, not a condition for successful assembly.
        constexpr double hand_sector=360./(3.*8.);
        const bool repeated_support=clamp.enabled && clamp.high.n>=24;
        // Capture before motion.begin() clears the last observation.
        // A loaded turn shorter than the estimator's own slack has no
        // resolved drive at all. Retouch lightly on the next grip.
        const bool short_loading=motion.n>=24 && motion.loading>=0. &&
                                 motion.seen<=across::tooth;
        const bool reindex=mode==6 && motion.n>=24 && history.forward &&
            motion.seen-std::max(0.,motion.loading)>=hand_sector+.20;
        // Is the nominal stroke compatible with a small rim reading?
        // Two quantized endpoints give a full bin of difference error.
        // Use the intervals only to start with lower pressure. A wrist
        // excursion is never evidence of ring rotation or insertion.
        const double projected=std::max(0.,motion.seen-across::tooth)*across::lead;
        const bool unresolved_drive=motion.n>=24 && motion.loading>=0. &&
            mark.increment<=trial.quant && projected<=mark.increment+trial.quant;
        if(mode==6)axial_relief=false;
        if(mode==6){grasp_pose=a.goal;recover=false;touch={};collar_visible=false;}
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
            extra_settle=0;
            approach_window={};pulse_window={};planned_extent=r[2];
            views=-2;positive_gap=false;moving_estimate=0.;reserve_guard={};early_brake=false;motion.begin();
            clamp.begin(approach && (motion.plausible(r[17])||mark.advance>=r[11]));
            provisional={};transition={};
            progress_log<<j<<','<<grip_history.resolving_strokes<<','<<grip_history.advance<<','
              <<grip_history.allowance<<','<<existing<<','<<skip<<','<<z_origin-sensor.q[2]<<','
              <<history.center(0.)<<','<<clamp.enabled<<','<<motion.mm()<<','<<motion.minimum(r[17])<<','<<approach<<'\n';
        }
        const bool close=clamp.enabled;
        const bool support=mode==6 && close && r[2]>0.;
        const double thrust=mode==6?(support?(flat?5.:24.):r[3]):0.;
        double build_time=support?3.:0.;
        bool building=support;
        const bool consolidate=mode==0 && flat && release.armed &&
            j==release.station+1 && attained() && !reg.active && !bridge.bad;
        tripod::fresh_proof=flat && support;
        // Before first contact, follow the established grip. Re-engaging
        // an already compressed seal needs the force reserve for a loaded
        // flank. The previous and current depths are both tactile.
        const double measured=mark.origin-mark.last;
        constexpr double compression=14.605-7.85;
        // One unresolved height increment can be perfectly normal
        // near seating. Treat it as a loss of useful feed only if the
        // low-load height is ahead of independent rotation evidence.
        const double observed_limit=across::lead*(history.path+history.path_sd());
        // The highest pad is the least advanced toward the socket.
        // Two differenced wrist height readings cost one bin in total.
        const double rim_offset=(tripod::max3(mark.cumulative)-
                                tripod::avg(mark.cumulative))/std::max(1.,mark.samples);
        const double rim_lower=measured-rim_offset-trial.quant;
        const bool unconfirmed_feed=repeated_support && mark.count>=2. &&
                mark.samples>=60. && !mark.reject && mark.increment<=trial.quant &&
                (short_loading || rim_lower>observed_limit);
        tripod::recontact=unconfirmed_feed || (mark.count>=2. && !mark.reject &&
            ((reindex && std::min(measured,measured-mark.increment)>=compression+trial.quant) ||
             (repeated_support && (measured<compression || unresolved_drive))));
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
            else if(rescue.shift==0. && grasp_pose[5]<channel.center &&
                    !(channel.valid && mark.high && mark.bearing && !reg.active &&
                      !reg.off_crown && !bridge.bad && !reverse_next &&
                      (touch.useful || clamp.challenge.active)))sense=-1.;
            window_start=channel.center+sense*.5*r[7]*rad;
            if(sense>0. && channel.valid && mark.high && mark.bearing && !reg.active &&
                !reg.off_crown && !bridge.bad && (touch.useful||clamp.challenge.active)){
                // Work only within the registered cable and wrist ranges.
                const auto* arm=p.servo.m;
                const auto* soft=arm->numeric_data+arm->numeric_adr[mj_name2id(arm,mjOBJ_NUMERIC,"soft_rad")];
                const double now=(a.goal[5]-channel.center)/rad,q=p.servo.enc->qpos[6];
                const double edge=steering[0]==2.?.5*r[7]:28.;
                const double hi=std::min(edge,now+(q-soft[12])/rad-4.);
                const double lo=std::max(-edge,now-(soft[13]-q)/rad+4.);
                const double travel=std::min(r[7],12.+last_unload[10]);
                // Returning to the last supported angle is only a prediction.
                // If necessary use an equivalent scallop sector. An
                // unproductive landing changes phase on the next open return.
                if(hi-lo>=travel){
                    const double spacing=360./(3.*8.);
                    const double prev=(grasp_pose[5]-channel.center)/rad;
                    double prefer=prev+.5*spacing;
                    if(touch.useful && touch.reliable()){
                        const double saved=(touch.wrist-channel.center)/rad;
                        const double full=360./8.;
                        prefer=saved+full*std::floor((hi-saved)/full);
                    }else{
                        // Eight lands and three fingers. Choose the centre
                        // of a *different* three-point arrangement. Use the
                        // last loaded roll, not the angle after springback.
                        const double alt=(touch.sampled_roll?(touch.last_roll-channel.center)/rad:now)+.5*spacing;
                        prefer=alt+spacing*std::floor((hi-alt)/spacing);
                    }
                    if(prefer<lo+travel)prefer+=spacing*std::ceil((lo+travel-prefer)/spacing);
                    if(prefer>hi)prefer-=spacing*std::ceil((prefer-hi)/spacing);
                    window_start=channel.center+rad*std::clamp(prefer,lo+travel,hi);
                }else if(hi>=lo)window_start=channel.center+hi*rad;
                else throw std::runtime_error("no wrist corridor");
            }
        }
        // A successful grip measured at rest by the same two cameras
        // provides one nominal landing angle for the whole connector type.
        // Leave the grip unchanged inside one observation bin.
        bool visual_return=false;
        if(mode==3 && engaged && r[7]>0. && collar_visible && mark.high &&
           mark.bearing && channel.valid && !reverse_next && !reg.active &&
           !reg.off_crown && !bridge.bad){
            const auto* arm=p.servo.m;
            const auto* soft=arm->numeric_data+arm->numeric_adr[mj_name2id(arm,mjOBJ_NUMERIC,"soft_rad")];
            const double current=(a.goal[5]-channel.center)/rad,q=p.servo.enc->qpos[6];
            const double edge=steering[0]==2.?.5*r[7]:28.;
            const double hi=std::min(edge,current+(q-soft[12])/rad-4.);
            const double lo=std::max(-edge,current-(soft[13]-q)/rad+4.);
            constexpr double max_rate=1.875*transfer_j::stroke/transfer_j::move_s;
            constexpr double overrun=(4.*.045+2.*tripod::dt)*max_rate;
            const double sweep_need=last_unload[10]+1.98+.20+overrun;
            constexpr double repeat=360./8.,entry=38.25,grid=.25;
            // Probe a full flute plus encoder uncertainty, rounded to
            // the angular resolution of the two depth observations.
            const double takeup=grid*std::round((1.98+.20)/grid);
            const double landing=entry+(touch.reliable()?0.:takeup);
            const double wanted=(collar_observation-channel.center)/rad-landing;
            const double candidate=wanted+repeat*std::floor((hi-wanted)/repeat);
            const double prediction=(window_start-channel.center)/rad;
            if(candidate>=lo+sweep_need && candidate<=hi &&
               std::abs(std::remainder(prediction-candidate,repeat))>grid){
                window_start=channel.center+candidate*rad;
                visual_return=true;
            }
            collar_visible=false;
        }
        std::array<double,COL> rewind{};
        if(mode==3 && engaged && r[7]>0. && mark.high && ((touch.useful||clamp.challenge.active)||visual_return) && channel.valid){
            // Keep the scheduled maximum speed when returning through
            // more than one nominal open-hand sweep.
            const double length=std::abs(window_start-a.goal[5])/rad;
            if(length>r[7]){
                std::copy_n(r,COL,rewind.begin());
                rewind[1]=r[1]*length/r[7];r=rewind.data();
                N=std::lround(r[1]/dt);
            }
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
        double advance=0.,rotation=0.,jam=0.,previous_ramp=0.,removed=0.;
        double brake_start=-1.;
        const bool capturing=mode==6 && r[2]>0. && !mark.bearing && !support &&
              mark.advance-trial.quant<=2.*article::half;
        const bool free_reference=reference.opened && std::abs(reference.ref_f)<3.*reference.sf;
        const bool lead_observed=mark.count>=2. && mark.advance>r[14];
        const bool hanging=capturing && free_reference && lead_observed;
        const bool following=history.forward && mark.increment>r[14] &&
             history.lower()>r[14] &&
             std::abs(mark.advance-across::lead*history.path)<=
                     std::max(r[14],across::lead*history.path_sd());
        if(hanging){
            constexpr double crest_rate=11.;
            std::copy_n(r,COL,paced.begin());
            if(channel.valid && steering[0]==1. && mark.increment>r[14] &&
               mark.advance+trial.quant<history.lower() && !mark.reject &&
               !reg.active && !bridge.bad){
                const auto* arm=p.servo.m;
                const auto* soft=arm->numeric_data+arm->numeric_adr[mj_name2id(arm,mjOBJ_NUMERIC,"soft_rad")];
                const double available=std::min(28.+(a.goal[5]-channel.center)/rad,
                                         (soft[13]-p.servo.enc->qpos[6])/rad-4.);
                if(available>r[2])paced[2]=available;
            }
            paced[1]=std::max(r[1]*paced[2]/r[2],1.875*paced[2]/crest_rate);
            r=paced.data();N=std::lround(r[1]/dt);
            build_time=transfer_j::move_s;
            N+=std::lround(build_time/dt);
        }
        int edge_packets=0;
        double onset_torque=0.;
        double origin_z=held_start,origin_roll=twist_start;
        double inhibited=-1.,blocked_goal=0.,return_arc=0.,return_time=0.;
        double resume=0.,repeat_time=0.;
        tripod::V tip_correction{};
        double bearing_time=-1.;
        const double align_force=capturing && !lead_observed ?
            std::min(r[3],r[19]):r[3];
        const double guide_plane=mark.chosen+7.85;
        double returned=0.;
        bool high_effort=false;
        int fresh_share=0,renew_ticks=0;
        bool reacquiring=false;
        bool lost_load=false;
        constexpr double transport=1.875*transfer_j::stroke/transfer_j::move_s;
        bool carrying=false;
        double carry_until=0.;
        double measured_start=-1.;
        // Four time constants of the common wrist filter. Integrate a
        // smooth decreasing rate over that interval. Its integral is
        // exactly half the interval, so command distance is preserved.
        double brake_time=std::min(4.*.045,mode==6?r[8]:0.);
        double short_load[6]{},recent_sum=0.;
        tripod::V prior_delta{},bridge_delta{};
        int recent_packets=0;
        double shared_room=1.;
        bool unsettled_grip=false;
        ledger.phase={};
        m[1]=d->time;
        m[11]=1.e6;m[12]=1.e6;m[13]=1.e6;
        const bool free_drive=engaged && mark.bearing && !flat &&
             !release.armed && release.station>=0 && !reverse_next &&
             table[COL*release.station+2]>0. && reference.opened &&
             std::abs(reference.ref_f)<3.*reference.sf && reference.maximum>service();
        const bool uncouple=free_drive && mode==5 && j==release.station+2;
        const bool parting=free_drive && mode==2 && j==release.station+3;
        const bool open_test=mode==3&&engaged&&r[4]>0.&&r[4]<10.&&r[7]==0.;
        if(open_test){N+=p.sys.hz;release.reset();}
        // Observe from the cable-sector midpoint, after the actual lift.
        // Never move a loaded hand just to repair a missing camera view.
        const bool inspect_open=open_test && release.armed && !reg.active && !bridge.bad &&
                       provisional.transfer && provisional.observable && high_work() &&
                       reserve_guard.eligible(bridge.band()) && attained();
        bool center_open=false;
        double view_target=channel.center;
        double view_time=0.;
        if(inspect_open){
            for(int k=0;k<count;k++)if(table[k*COL]==8.)view_time=table[k*COL+1];
            if(view_time<=0.||!channel.valid)throw std::runtime_error("no cable view");
            N+=std::lround(view_time/dt);
        }
        auto& test=clamp.challenge;
        bool yielding=false;
        double recede=0.;
        tripod::V aperture{};
        double clear_origin=0.;
        double lowest_arm=0.;
        double light_origin=0.;
        transfer_j::Window before_brake{},brake_block{};
        int settle_blocks=0;
        bool waiting_for_rest=false;

        if(mode==5 && release.armed){
            const auto key=std::string(log)+".transfer_at_"+std::to_string(j);
            Station(key,false).visit(j,p,memory,a,sensor,wrist,out,daq,bridge,release,clamp,motion);
        }
        tripod::probe_pressure=0.;
        if(mode==5 && flat && release.armed && attained()){
            // Estimate effective tangential leverage at the actual held
            // grip. This is only a pressure command, never a grip credit.
            const double moment=std::max(0.,approach_window.crest-3.*reference.sm);
            const double efficiency=std::clamp(moment/(.003*tripod::radius*19.6),tripod::mu,1.);
            tripod::probe_pressure=1.12*service()/(.003*tripod::radius*efficiency);
        }
        const double held_pressure=tripod::probe_pressure;
        if(mode==5 && release.station>=0){
            const double room=planned_extent-out[COL*release.station+16];
            test.begin(clamp.enabled&&release.armed,room,last_unload[10],
                       clamp.high.axial,reference.ref_f,r[2]);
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
            const double before_z=a.goal[2];
            double drive_fraction=1.;
            double transfer_room=1.;
            double turning_speed=0.;
            bool stop=false;
            const auto packet=across::Packet::from(sensor.q,f);
            const bool delivered=(step%(8*subdiv)==0);

            auto off_axis=[&](){
                const double R=tripod::radius;
                const double F=std::max(0.,f[2]-reference.ref_f);
                const double noise=3000.*std::hypot(reference.sm,reference.sm);
                const double M=sensor.measured[5]-a.bias[5]-1000.*reference.ref_m;
                return std::hypot(f[3],f[4])>R*std::max(0.,f[2])+noise &&
                       F>3.*reference.sf && M>R*std::max(align_force,F)+noise;
            };
            if(capturing && (hanging || !lead_observed) && !reg.active && !bridge.bad){
                // Resolve a bending moment against the current wrist
                // reaction, not against commanded depth or visual pose.
                const double R=tripod::radius;
                const double bend=std::hypot(f[3],f[4]);
                const double noise=3000.*std::hypot(reference.sm,reference.sm);
                const double outside=bend-R*std::max(0.,f[2])-noise;

                if(delivered && inhibited<0.){
                    const double M=sensor.measured[5]-a.bias[5];
                    constexpr double tan_a=7.62/(2.*3.141592653589793*20.);
                    constexpr double lever=20.*(.12+tan_a)/(1.-.12*tan_a);
                    if(age<=build_time){
                        origin_z=sensor.q[2];origin_roll=sensor.q[5];
                    }
                    const double feed=origin_z-sensor.q[2];
                    const double lead=(origin_roll-sensor.q[5])*(7.62/(2.*3.141592653589793));
                    const bool loss_of_feed=lead-feed>2.*r[14]+1.e-8;
                    // During the initial, unconfirmed turn, bending plus
                    // sustained high torsion is cause for release even
                    // before there is an axial feed measurement.
                    const double F=std::max(0.,f[2]-reference.ref_f);
                    const bool blocked=hanging?
                        (F>=r[13] || loss_of_feed) && outside>0.&&f[2]>3.*reference.sf &&
                        M>lever*std::max(0.,f[2])+noise:
                        off_axis();
                    if(blocked && !edge_packets)onset_torque=M;
                    edge_packets=blocked?edge_packets+1:0;
                    if(edge_packets>=6 && (hanging || M-onset_torque>noise)){
                        inhibited=age;
                        blocked_goal=rotation;
                        if(!hanging){
                            return_arc=std::min(std::max(0.,rotation),r[10]);
                            return_time=1.875*return_arc/11.;
                        }
                        const int stop_at=i+1+int(std::lround((4.*.045+return_time)/dt));
                        N=hanging?std::min(N,stop_at):stop_at;
                        if(return_arc>0.){
                            // Estimate eccentricity over the loaded span.
                            const double h=.5*(guide_plane+42.6);
                            tripod::V moment={f[3]+h*f[1],f[4]-h*f[0],0.};
                            const double clearance=2.*(17.9705-17.837147)/7.85;
                            const double threshold=3.*std::hypot(1000.*reference.sm,h*reference.sf);
                            tip_correction=tripod::scale(clearance/std::max(threshold,tripod::norm(moment)),moment);
                            resume=inhibited+return_time+transfer_j::move_s;
                            repeat_time=1.875*(r[2]-blocked_goal+return_arc)/11.;
                            N=int(std::lround((resume+repeat_time)/dt));
                            edge_packets=0;
                        }
                    }
                }
            }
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
                        pulse_window.sample(packet.moment-reference.ref_m,(sensor.measured[5]-a.bias[5])*.001-reference.ref_m,packet.roll,a.goal[5]/rad);
                        if(flat && !reg.active && !bridge.bad && !test.violation &&
                            test.n<transfer_j::length-24)
                            touch.probe(reg.model,sensor.q[5],T,service(),
                                         3.*reference.sm/(tripod::radius*.001));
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
            // Use the existing post-turn quiet time. The last 24 bridge
            // packets immediately preceding the probe define its reserve.
            // Keep the original moving estimate for the diagnosis.
            if(delivered && mode==0 && j==shoulder+1 && shoulder>=0 && j>0 &&
               table[(j-1)*COL]==6. && table[(j-1)*COL+2]>0. && !reg.active)
                reserve_guard.add(bridge.smooth);
            if(consolidate && delivered && age>=r[1]-.005 &&
                 age<r[1]+transfer_j::move_s && !reg.active && !bridge.bad &&
                 !reserve_guard.eligible(bridge.band())){
                // Allow only one short interval each time. A safety event
                // or the normal capacity test terminates the extra dwell.
                N=std::max(N,i+1+p.sys.hz/100);
            }
            if(mode==6&&delivered&&!check.active){
                motion.observe(packet.roll,packet.force-reference.ref_f,packet.moment-reference.ref_m,reference.sf,reference.sm,bridge);
                reserve_guard.add(bridge.smooth);
                moving_estimate=reserve_guard.balanced(bridge.band());
                curve.observe(packet,reference,.001*r[7],r[19],r[23]);
                if(support && r[2]>0. && age>build_time)approach_window.sample(packet.moment-reference.ref_m,(sensor.measured[5]-a.bias[5])*.001-reference.ref_m,packet.roll,a.goal[5]/rad);
                inputs.sample(packet);
                if(r[2]<0.)backoff.sample(packet.roll,sensor.measured[5]*.001);
            }
            if(mode==12){
                const bool settling=mark.phase==2.;
                const bool done=mark.sample(dt,age,sensor.q[2],finger_packet,bridge.smooth,bridge.raw,
                                            f[2]-reference.ref_f,delivered);
                // After a verified reset, use the newly accepted
                // tactile datum on the same terms as any other grip.
                if(!settling && mark.phase==2. && !mark.reject){
                    reg.off_crown=0.;
                    if(mark.bearing && !reverse_next && !reg.active &&
                             !bridge.bad && j+3<count && table[(j+3)*COL]==6. &&
                             table[(j+3)*COL+2]>0.){
                        const double lead=table[(j+3)*COL+2]*7.62/360.;
                        if(mark.high || mark.advance+lead>=14.605-7.85){
                            mark.high=1.;
                            loaded<<j<<','<<step<<','<<mark.advance<<','<<mark.increment<<','<<mark.dispersal
                                  <<','<<mark.chosen<<','<<27.8000<<std::endl;
                            shoulder=j+3;
                            mark.chosen=27.8000;
                        }
                    }
                }
                if(shoulder==j+3 && mark.phase==3. && delivered &&
                    !reg.active && !bridge.bad && !mark.reject){
                    // Follow a continuous closing path while the tip is clear.
                    // No squeeze until normal feedback resumes on the grip.
                    const double u=smooth((age-mark.timing)/1.25);
                    const double* partial=table+COL*(count-8);
                    if(partial[0]!=7.)throw std::runtime_error("invalid clearance posture");
                    for(int k=0;k<3;++k)
                        mark.cmd[k]=tripod::Rim::free[k]+u*(partial[2+k]-tripod::Rim::free[k]);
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
                // Share the 4 mm withdrawal between partial opening and
                // the usual clearance motion. Never lift through an alarm,
                // final proof or an unreliable bridge signal.
                if(flat && mark.chosen>26.6 && !clamp.challenge.active &&
                   j==shoulder+3 && axial_relief && !reg.active && !bridge.bad){
                    const double credit=mark.chosen-26.6;
                    advance_lift=credit*ramp;
                    a.goal[2]=start[2]+advance_lift;
                }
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
                if(open_test && !reg.active && !bridge.bad && free_reference && mark.count>=2. && !mark.bearing && mark.advance<2.*article::half){
                    a.goal[3]=(1.-ramp)*start[3];a.goal[4]=(1.-ramp)*start[4];
                }
                if(open_test && advance_lift>0.)
                    a.goal[2]-=ramp*std::min(advance_lift,r[4]);
                if(spread)a.goal[2]=start[2]-ramp*tripod::hover;
                if(spread)a.goal[5]=start[5]+smooth(age/(.5*r[1]))*(channel.center-start[5]);
                else if(r[7]!=0.)a.goal[5]=start[5]+ramp*(window_start-start[5]);
                else if(inspect_open && center_open && age>r[1] && !reg.active && !bridge.bad)
                    a.goal[5]=start[5]+smooth((age-r[1])/view_time)*(view_target-start[5]);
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
                bool reserve=envelope>=r[2]-last_unload[10];
                // The wrist can attain the direct-drive benchmark
                // during compression. Preserve useful contact through
                // at most one additional proof arc. A loss of load or
                // either of the original limits can stop it earlier.
                if(flat && support && attained() && measured_start<0.)
                    measured_start=rotation;
                if(delivered && support && flat){
                    const double packet_moment=(sensor.measured[5]-a.bias[5])*.001-reference.ref_m;
                    auto& previous=short_load[recent_packets++%6];
                    recent_sum+=packet_moment-previous;
                    previous=packet_moment;
                }
                const bool at_limit=measured_start>=0. && recent_packets>=6 &&
                        recent_sum/6.>fixture_reference+3.*std::hypot(reference.sm,reference.sm);
                if(at_limit && brake_start<0.)brake_time=tripod::dt;
                const bool finish=at_limit || (high_effort &&
                    recent_packets>=6 && recent_sum/6.<service()) || (measured_start>=0. &&
                    (rotation-measured_start+transport*(.5*brake_time+2.*dt)>=transfer_j::stroke ||
                       clamp.high.torque<service()));
                if(delivered && support && flat && clamp.high.n>=24 &&
                    !reg.active && !bridge.bad && moving>0.)
                    touch.sample(reg.model,sensor.q[5],clamp.high.torque,service(),
                         3.*reference.sm/(tripod::radius*.001),attained(),
                         tripod::recontact && recent_packets>=6?recent_sum/6.:0.,
                         fresh_share,reacquiring);
                if(delivered){
                    renew_ticks=reacquiring?renew_ticks+1:0;
                    // At most one window of sensor delay and one for
                    // the new sustained measurement. No repeated drive.
                    if(renew_ticks>=2*24)touch.lost=true;
                }
                if(support && flat && channel.valid && reserve && brake_start<0. &&
                   !carrying && !touch.lost && !finish && jam<.10 && !reg.active && !bridge.bad &&
                   clamp.high.n>=24 &&
                   (clamp.high.torque>service() ||
                    (clamp.high.torque>3.*reference.sm && clamp.high.axial>3.*reference.sf &&
                     reference.opened && mark.bearing)) &&
                   tripod::min3(bridge.smooth)>bridge.band()){
                    // A loaded turn can use the original positive sector.
                    // The shortened pulse duration alone cannot say when
                    // the useful motion has ended. Use the current encoder
                    // for the J7 reserve and the observed jacket direction.
                    const auto* arm=p.servo.m;
                    const double* soft=arm->numeric_data+arm->numeric_adr[mj_name2id(arm,mjOBJ_NUMERIC,"soft_rad")];
                    const double motor=rotation+(soft[13]-p.servo.enc->qpos[6])/rad-4.;
                    const double sweep_limit=table[j*COL+2];
                    const double edge=steering[0]==2.?.5*sweep_limit:28.;
                    const double cable=(start[5]-channel.center)/rad+edge;
                    // An unrestricted window can accommodate the planned
                    // forward sweep plus its independent test. At an
                    // occluded exit the original sector is the upper bound.
                    const double extent=steering[0]==1.?std::min(motor,cable):
                        std::min({motor,cable,sweep_limit});
                    const double left=extent-rotation-last_unload[10];
                    if(left>transport*brake_time){
                        planned_extent=extent;carrying=true;
                        carry_until=moving+left/transport+transfer_j::move_s;
                        N=i+2+int(std::ceil((carry_until-moving+brake_time)/dt));
                    }
                }
                if(carrying)reserve=finish || moving>=carry_until ||
                    rotation+transport*(.5*brake_time+2.*dt)>=planned_extent-last_unload[10];
                // A single redistribution or a falling torque alone
                // is insufficient. Only when the existing purchase check
                // has failed AND both wrench components have dropped
                // relative to the last measured 100 ms, stop increasing
                // the target roll. The hand and arm still settle physically.
                if(delivered && support && flat && touch.lost && brake_start<0. &&
                   !reg.active && !bridge.bad && clamp.high.n>=24){
                    const double drop_f=clamp.high.axial-(packet.force-reference.ref_f);
                    const double drop_m=clamp.high.torque-(packet.moment-reference.ref_m);
                    lost_load=drop_f>3.*std::hypot(reference.sf,reference.sf) &&
                              drop_m>3.*std::hypot(reference.sm,reference.sm);
                }
                if(support && flat && (touch.lost||finish))reserve=true;
                if(support && brake_start<0. && brake_time>0. &&
                   (jam>=.10 || reserve) && (carrying || moving+brake_time<r[1]))brake_start=moving;
                if(brake_start>=0.){
                    const double x=std::clamp((moving-brake_start)/brake_time,0.,1.);
                    scale_time=1.-smooth(x);
                    virtual_time=brake_start+brake_time*(x-x*x*x*x*(2.5-3.*x+x*x));
                    ramp=smooth(virtual_time/r[1]);
                }
                const double u=std::clamp(virtual_time/r[1],0.,1.);
                const double requested_rate=r[2]*30.*u*u*(1.-u)*(1.-u)/r[1];
                // Use the last delivered sensor packet. Both endpoints
                // already belong to the L squeeze and protective envelopes.
                double fraction=1.;
                if(support && tripod::flat_finish){
                    // Use the measured velocity scale of the proof. The
                    // first pressure loop returns to its constant holding
                    // reference, independent of measured resistance.
                    const double test_rate=1.875*transfer_j::stroke/transfer_j::move_s;
                    // A fast load excursion can reduce forward movement
                    // immediately. The independent filtered test still
                    // needs the original 12 observations.
                    const double fast=recent_packets>=6?std::max(recent_sum/6.,short_load[(recent_packets-1)%6]-3.*reference.sm):0.;
                    const double excess=fast-required_moment();
                    if(excess>0. && touch.useful && !touch.lost && !reg.active && !bridge.bad)
                        high_effort=true;
                    // Ignore common-mode digital excursions. A rising
                    // and a falling bridge together indicate redistribution.
                    if(delivered){
                        const auto delta=tripod::sub(bridge.raw,bridge.smooth);
                        bridge_delta=tripod::scale(.5,tripod::sum(delta,prior_delta));
                        prior_delta=delta;
                    }
                    const double swing=std::min(tripod::max3(bridge_delta),-tripod::min3(bridge_delta));
                    const double band=bridge.band();
                    // Either the rim measurement has reached the seal
                    // band, or this is a further drive on measured support.
                    // Slow down only on actual measured load transfer.
                    if(mark.advance>=compression || repeated_support)
                        transfer_room=std::clamp(2.-swing/band,0.,1.);
                    // Do not wind up while a stale low packet is in dispute.
                    // The usual braking and overload paths remain active.
                    const double recovery=lost_load?0.:!reacquiring?1.:
                        (fresh_share>=6 && !touch.lost?smooth(touch.positive/24.):0.);
                    // The 45 ms load estimate can miss the start of
                    // a torque rise. Allocate only its *missing* tangential
                    // component to the three pads before limiting speed.
                    // This cannot make the existing speed envelope larger.
                    double expected=tripod::max3(reg.model.risk);
                    if(unconfirmed_feed && touch.useful && !touch.lost &&
                       !reg.active && !bridge.bad && recent_packets>=6){
                        const double rise=fast-(packet.moment-reference.ref_m)-3.*reference.sm;
                        const double extra=std::max(0.,rise)/(.003*tripod::radius);
                        for(int h=0;h<3;h++){
                            const double base=reg.model.risk[h];
                            const double y=std::max(0.,reg.model.side[h]);
                            expected=std::max(expected,std::sqrt(base*base+extra*(2.*y+extra)));
                        }
                    }
                    // The bridge transient can clear in a few packets,
                    // even while a rising wrist torque is not yet seen
                    // by the 45 ms estimate. Do not restore full speed
                    // until the two observed moments have caught up.
                    const bool rising=fast>packet.moment-reference.ref_m+3.*reference.sm;
                    // On the first crossing, retain a transfer only when
                    // the fast torque already carries the working load
                    // but its 100 ms mean has never sustained that load.
                    if(measured>=compression && measured-mark.increment<compression &&
                       transfer_room<1. && rising && fast>service() && curve.maximum<service())
                        unsettled_grip=true;
                    shared_room=unsettled_grip && rising ?
                        std::min(shared_room,transfer_room):transfer_room;
                    const double room=high_effort?0.:recovery*std::min(shared_room,
                        std::clamp((tripod::limit-expected)/(tripod::limit-26.2),0.,1.));
                    if(excess>0. && touch.useful && !touch.lost && !reg.active && !bridge.bad){
                        const double width=3.*std::hypot(reference.sm,reference.sm);
                        const double deficit=std::max(0.,required_moment()-approach_window.crest);
                        const double yield=transport*std::clamp((excess-width-deficit)/(4.*width),0.,1.);
                        returned=std::min(.20,returned+dt*yield);
                    }
                    fraction=room*std::min(1.,test_rate/std::max(.001,requested_rate));
                    drive_fraction=scale_time*room;
                    removed+=(1.-fraction)*std::max(0.,ramp-previous_ramp);
                    previous_ramp=ramp;
                    ramp-=removed;
                }
                double speed=requested_rate*scale_time*fraction;
                if(carrying){
                    speed=transport*drive_fraction;
                    ramp=(rotation+dt*speed)/r[2];
                }
                if(inhibited>=0.){
                    // Bounded back-off on an unsupported, resisting
                    // entrance. Reduce the original forward command only.
                    speed=0.;drive_fraction=0.;
                    if(!reg.active && !bridge.bad && return_time>0.){
                        ramp=(blocked_goal-return_arc*smooth((age-inhibited)/return_time))/r[2];
                        if(age>=resume && repeat_time>0.){
                            const double x=std::clamp((age-resume)/repeat_time,0.,1.);
                            const double left=r[2]-blocked_goal+return_arc;
                            ramp+=left*smooth(x)/r[2];
                            speed=left*30.*x*x*(1.-x)*(1.-x)/repeat_time;
                            if(delivered){
                                edge_packets=off_axis()?edge_packets+1:0;
                                if(edge_packets>=6){
                                    return_time=0.;
                                    N=std::min(N,i+1+int(std::lround(4.*.045/dt)));
                                }
                            }
                        }
                    }else ramp=rotation/r[2];
                }
                turning_speed=speed;
                a.goal[5]=start[5]-rad*r[2]*ramp;
                if(returned>0.)a.goal[5]+=returned*rad;
                double v=std::clamp(r[9]*(7.62/360.)*speed+(thrust-f[2])*r[4],-r[5],r[5]);
                rotation=r[2]*ramp;
                if(support){
                    // Compensate the unit-rate wrist position correction while
                    // maintaining the measured support. No true lead or depth.
                    const double target=thrust*smooth(age/1.5);
                    v=std::clamp((7.62/360.)*speed+.26*(target+reference.ref_f-f[2])
                            +.65*(a.goal[2]-sensor.q[2]),-r[5],r[5]);
                }
                if(!mark.bearing&&!support&&r[2]>0.){
                    const double preload=r[13]*smooth(std::min(1.,age/.75));
                    v=std::clamp((7.62/360.)*speed+.26*(preload+reference.ref_f-f[2])+.65*(a.goal[2]-sensor.q[2]),-r[5],r[5]);
                }
                if(hanging){
                    const double target=r[3]*smooth(age/1.5);
                    const double push=target+reference.ref_f-f[2];
                    v=std::clamp((7.62/360.)*speed+.26*push+.65*(a.goal[2]-sensor.q[2]),-r[5],r[5]);
                }
                if(inhibited>=0. && return_time>0. && age>=inhibited+return_time){
                    const double settle=smooth((age-inhibited-return_time)/1.5);
                    const double push=settle*align_force+reference.ref_f-f[2];
                    v=std::clamp((7.62/360.)*speed+.26*push+.65*(a.goal[2]-sensor.q[2]),-r[5],r[5]);
                }else if(inhibited>=0.){
                    // Bleed axial loading under the existing speed
                    // envelope. A fresh grip will retest the entrance.
                    const double light=std::max(r[19]*.25,3.*reference.sf);
                    v=std::clamp(.26*(light+reference.ref_f-f[2])+.65*(a.goal[2]-sensor.q[2]),-r[5],0.);
                }
                // Pressure following can advance the wrist faster than the
                // nut. Use the *measured* wrist arc as a generous allowance
                // even with slip. Never infer thread depth or seating here.
                if(flat && support && !repeated_support && mark.samples>=60. &&
                   !mark.reject && !reg.active && !bridge.bad){
                    const double arc=std::max(0.,twist_start-sensor.q[5]);
                    const double plunge=held_start-sensor.q[2]-arc*7.62/(2.*M_PI);
                    const double spread=std::max(2.*trial.quant,mark.dispersal);
                    if(plunge>spread){
                        // Decompress the excess over one wrist observation
                        // window. Keep the existing speed and alarm limits.
                        v=std::clamp(v-(plunge-spread)/.10,-r[5],r[5]);
                        axial_relief=true;
                    }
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
                        (f[5]>r[7] && f[2]>r[13] && (hanging?speed:requested_rate)>r[20]))jam+=dt*scale_time;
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
                    if(flat && mark.chosen>26.6){
                        // Prescribed unladen approach offset. Start the
                        // standard retraction as the fingers depressurize.
                        // Bound it by the peak of the programmed 4 mm lift.
                        const double amount=mark.chosen-26.6;
                        const double tau=(step-transition.trigger)*dt;
                        // Reserve outward motion early against compliance
                        // recovery. The pressure handoff still triggers this
                        // trajectory and measured lift controls the aperture.
                        constexpr double cap=1.875*4./1.2;
                        const double rise=std::min(.045,amount/cap);
                        const double duration=amount/cap+rise;
                        const auto ramp=[&](double t){
                            const double u=std::clamp(t/rise,0.,1.);
                            return cap*rise*u*u*u*(1.-.5*u);
                        };
                        const double now=held_pressure<=0. && transition.witness?
                            amount*smooth(tau*4./(amount*1.2)):
                            tau<rise?ramp(tau):
                            (tau<=duration-rise?cap*(tau-.5*rise):
                             amount-ramp(duration-tau));
                        a.goal[2]+=now-recede;
                        recede=now;
                    }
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
                    const double demand=test.target;
                    if(flat && attained()){
                        // Maintain rather than bleed the already measured
                        // low thrust while rolling. No extra press at release.
                        const double v=std::clamp((f[2]-demand)*.26+
                            (sensor.q[2]-a.goal[2]),-2.,2.);
                        a.goal[2]=std::clamp(a.goal[2]+dt*v,start[2]-1.,start[2]+r[5]);
                    }else{
                        const double v=std::clamp((f[2]-demand)*r[3],-r[4],r[4]);
                        a.goal[2]=std::clamp(a.goal[2]+dt*v,start[2],start[2]+r[5]);
                    }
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
            }else if(consolidate && !reg.active && !bridge.bad){
                // Return at most two encoder ticks of stored wrist twist.
                // No additional progress or proof is credited on this hold.
                const double actual=(sensor.measured[5]-a.bias[5])*.001-reference.ref_m;
                const double high=std::min(actual,packet.moment-reference.ref_m);
                const double rate=std::clamp((high-service())/(fixture_reference-service()),0.,1.);
                // Only the unused part of the same two encoder ticks.
                // No time, travel or work is added to the proof allowance.
                const double commanded=out[COL*release.station+16]*rad;
                const double moved=grasp_pose[5]-start[5];
                const double budget=std::clamp(.20*rad-(commanded-moved),0.,.20*rad);
                const double vmax=transport*rad;
                a.goal[5]=std::min(start[5]+budget,a.goal[5]+dt*vmax*rate);
            }else if(mode!=0)throw std::runtime_error("unknown action");
            // A test below the drive reference is not a request
            // to keep inserting. Use a one-sided axial velocity floor
            // until ordinary controlled opening or active protection.
            if(mode==5 && test.active && flat && held_pressure<=0. &&
               !transition.drain && !reg.active && !bridge.bad){
                const double arc=std::max(0.,twist_start-sensor.q[5]);
                const double free_z=trial.quant+7.62*arc/(2.*M_PI);
                const double lost_z=held_start-sensor.q[2]-free_z;
                if(lost_z>1.e-9){
                    const double rate=std::min(2.,lost_z/.10);
                    a.goal[2]=std::min(start[2]+r[5],std::max(a.goal[2],before_z+rate*dt));
                }
            }
            if((uncouple||parting) && !test.active && !reg.active &&
               !bridge.bad && channel.valid && tripod::min3(bridge.smooth)>bridge.band()){
                // Cancel only the reverse part of the unit-rate roll
                // feedback as contact relaxes. Stay inside the open-hand
                // corridor, the wrist soft range and the proof-speed cap.
                const auto* arm=p.servo.m;
                const auto* bounds=arm->numeric_data+arm->numeric_adr[mj_name2id(arm,mjOBJ_NUMERIC,"soft_rad")];
                const double arc=steering[0]==2.?.5*table[COL*release.station+2]:28.;
                const double left=std::min((a.goal[5]-channel.center)/rad+arc,
                          (bounds[13]-p.servo.enc->qpos[6])/rad-4.);
                const double lag=(a.goal[5]-sensor.q[5])/rad;
                const double rate=std::clamp(lag+0.,0.,transport);
                a.goal[5]-=rad*std::min(std::max(0.,left),dt*rate);
            }
            // The joint servo adds a unit-rate position correction. Remove
            // this contribution before applying lateral impedance. A fixed
            // unloaded centre confines motion across regrips. During support
            // a shear reaction must not store an internal twisting couple.
            if(reg.anchored&&!reg.active&&((mode==6&&support)||(mode==5&&test.active))){
                for(int k=0;k<2;k++){
                    const double actual=reg.model.free_xy[k];
                    const double track=reg.anchor[k]+reg.adjust[k]-actual;
                    const double shear=f[k]-reg.model.rest[k];
                    double speed=actual-a.goal[k]+2.*track+.45*shear;
                    if(flat && support && touch.useful && !touch.lost && !bridge.bad &&
                       (mark.advance>=compression || repeated_support)){
                        // The observed excess over smooth Coulomb resistance
                        // is evidence of mechanical purchase only. Favour it
                        // for drive unless the same digit is already loaded.
                        const auto& e=reg.model;
                        tripod::V planar{};
                        for(int h=0;h<3;++h){
                            const double cone=tripod::mu*std::max(1.,e.normal[h]);
                            const double weight=std::clamp((e.side[h]-cone)/cone,0.,1.);
                            const double room=std::clamp((tripod::limit-e.risk[h])/
                                                        (tripod::limit-21.4),0.,1.);
                            planar=tripod::sum(planar,tripod::scale(weight*room,tripod::t[h]));
                        }
                        // The three tangents sum to zero. The minimum norm
                        // planar component affects only the load differences.
                        const auto inertial=tripod::apply(tripod::rot(sensor.q),
                             tripod::apply(tripod::rot(channel.offset),planar,true));
                        double lift=-(2./3.)*rad*turning_speed*tripod::radius*inertial[k];
                        if(unresolved_drive && repeated_support && !mark.reject &&
                           measured>=compression && tripod::avg(e.risk)>26.2){
                            // Form the two independent errors at fixed
                            // net operating torque. The tangent triad has
                            // Gram matrix 1.5 I in the horizontal plane.
                            tripod::V excess{};
                            for(int h=0;h<3;++h)
                                excess=tripod::sum(excess,tripod::scale(
                                     (2./3.)*(e.side[h]-tripod::avg(e.side)),tripod::t[h]));
                            const double alpha=std::clamp((tripod::avg(e.risk)-26.2)/(27.6-26.2),0.,1.);
                            const auto velocity=tripod::apply(tripod::rot(sensor.q),
                                  tripod::apply(tripod::rot(channel.offset),excess,true));
                            lift+=alpha*(.45*velocity[k]-lift);
                        }
                        // Keep the unloaded reference. Clip the drift term
                        // to a single calibrated rib opening on either side.
                        const double rim=tripod::radius*rad*1.84;
                        speed=actual-a.goal[k]+lift+2.*(track-tripod::bound(track,rim));
                    }
                    a.goal[k]+=dt*std::clamp(speed,-4.,4.);
                }
            }
            if(mode==6&&reg.anchored&&!support&&!reg.active){
                const bool release_edge=hanging || inhibited>=0.;
                const double origin[]={a.goal[0],a.goal[1]};
                for(int k=0;k<2;k++){
                    const double dx=reg.anchor[k]+reg.adjust[k]-a.goal[k];
                    const double track=reg.anchor[k]+reg.adjust[k]-reg.model.free_xy[k];
                    const double centre=1.8*dx+2.*track;
                    const double relax=reg.model.free_xy[k]-a.goal[k]+.26*(f[k]-reg.model.rest[k]);
                    a.goal[k]+=dt*std::clamp(release_edge?relax:centre,-1.5,1.5);
                }
                if(!hanging && inhibited>=0. && !bridge.bad){
                    const double x=age-inhibited-return_time;
                    if(delivered && bearing_time<0. && x>=1.5 &&
                       f[2]-reference.ref_f>=align_force)bearing_time=x;
                    const double carry=bearing_time<0.?1.:1.-smooth((x-bearing_time)/(4.*.045));
                    const double ds=return_time>0.?carry*(smooth(x/transfer_j::move_s)-
                                                     smooth((x-dt)/transfer_j::move_s)):0.;
                    for(int k=0;k<2;k++){
                        const double pivot=(k?1.:-1.)*guide_plane*tip_correction[1-k]*ds;
                        a.goal[k]=std::clamp(a.goal[k]+pivot,origin[k]-1.5*dt,origin[k]+1.5*dt);
                        a.goal[k+3]+=ds*tip_correction[k];
                    }
                }else if(hanging&&!following&&!bridge.bad){
                    const double h=42.6;
                    const double sigma=std::hypot(1000.*reference.sm,h*reference.sf);
                    tripod::V M={f[3]+h*f[1],f[4]-h*f[0],0.};
                    const double size=tripod::norm(M);
                    const double rate=.26*std::max(0.,size-3.*sigma)/(tripod::radius*tripod::radius);
                    const double angle=std::min(rate,4.*rad)*dt/std::max(1.e-9,size);
                    const double limit=2.*(17.9705-17.837147)/7.85;
                    tripod::V q={a.goal[3]+angle*M[0],a.goal[4]+angle*M[1],0.};
                    q=tripod::scale(std::min(1.,limit/std::max(1.e-9,tripod::norm(q))),q);
                    // Preserve a single common lateral command budget
                    // for the pivot AND the compliant translation.
                    const double delta[] = {h*(a.goal[4]-q[1]),h*(q[0]-a.goal[3])};
                    for(int n=0;n<2;n++){
                        const double next=a.goal[n]+delta[n];
                        a.goal[n]=std::clamp(next,origin[n]-1.5*dt,origin[n]+1.5*dt);
                    }
                    a.goal[3]=q[0];a.goal[4]=q[1];
                }
            }
            if(delivered){
                // Only freeze the programmed squeeze profile at its dwell.
                // Physical time and all sensor and safety timers keep running.
                const double grip_age=(mode==5&&test.active&&age>=transfer_j::duration)?
                           std::max(transfer_j::duration,age-.1*settle_blocks):age;
                tripod::Sample rcv{double(step),double(j),double(mode),grip_age,double(daq.frame),
                    double(zero_window&&age>=r[1]-.125),double(mode==5&&test.active?(transition.drain?2:1):0),
                    double(close&&(mode==6||(mode==0&&j==release.station+1))),double(mark.high && !flat),double(bridge.bad||tripod::saturated(daq.digital)),
                    finger_packet,bridge.raw,bridge.smooth,previous_command,a.digits,sensor.q,a.low,channel.offset};
                // Same work and rotation-noise allowance as high_work,
                // using the original planned 3.75 degree stroke.
                tripod::reference_torque=(.55+3.*reference.sm)*(1.+.20/transfer_j::stroke);
                tripod::bridge_uncertainty=bridge.band();
                tripod::braced=mode==6 && flat && touch.useful && !touch.lost &&
                                (!reacquiring || fresh_share>=6) &&
                                !reg.active && !bridge.bad;
                if(mode==5 && test.active && held_pressure>0. && age<=transfer_j::duration){
                    const double u=std::clamp(age/transfer_j::move_s,0.,1.);
                    const double share=16.*u*u*(1.-u)*(1.-u);
                    // Ignore apparent extra budget due to the last
                    // two encoder bins. Under a deficit keep the old
                    // envelope. Never ask for more than smooth-pad load.
                    const double progress=std::max(0.,test.start-test.prev);
                    const double target=service()*rad*(transfer_j::stroke+.20);
                    const double remaining=rad*std::max(.20,transfer_j::stroke-progress);
                    const double unit=.003*tripod::radius*tripod::mu;
                    const double demand=std::max(held_pressure,(target-test.work)/(remaining*unit));
                    // With a simultaneous correcting rotation, axial
                    // work alone no longer represents wrist work.
                    // Retain the original envelope while leveling.
                    const bool correcting=mode==5 && flat && held_pressure>0. && test.active && !reg.active &&
                   !bridge.bad && channel.valid && mark.samples>=60. && !mark.reject &&
                   mark.minB<=.5*flexion::quant;
                    const double smooth=correcting?.55/unit:std::min(.55/unit,demand);
                    tripod::probe_pressure=held_pressure+share*(smooth-held_pressure);
                }
                load_report=reg.update(rcv);
                if(transfer_room<1. && !reg.active && !bridge.bad){
                    const auto& swing=bridge_delta;
                    for(int h=0;h<3;++h){
                        const double amount=std::max(0.,swing[h]-bridge.band());
                        if(amount<=0.)continue;
                        const double release=std::min(.12,.16282*(amount/.118)/(.009*reg.stiff[h]));
                        const double low=.545-(h==1?.095:0.);
                        load_report.act[h]=std::min(load_report.act[h],
                            std::max(low,previous_command[h]-release*tripod::dt));
                    }
                }
                // When the drive throttles, scale the actual positive
                // position increment with it. Never clip relief or change an alarm.
                if(!reg.active && drive_fraction<1.)for(int k=0;k<3;k++)
                    if(load_report.act[k]>previous_command[k])
                        load_report.act[k]=previous_command[k]+drive_fraction*
                           (load_report.act[k]-previous_command[k]);

                // Normal clearance trajectory only, never increase a
                // measured target or delay an active protective retreat.
                if(mode==5 && flat && mark.chosen>26.6 && !reg.active && !bridge.bad){
                    const auto* half=table+(count-8)*COL;
                    // Release the stored closure first. An open motion
                    // also moves a pad axially towards the flange. Grant
                    // only the clearance that has already been measured.
                    if(transition.drain && step==transition.trigger){
                        aperture=finger_packet;
                        lowest_arm=clear_origin=sensor.q[2];
                    }
                    if(transition.drain)
                        lowest_arm=std::clamp(std::min(lowest_arm,sensor.q[2]),
                                              clear_origin-trial.quant,clear_origin);
                    const double lift=std::max(0.,sensor.q[2]-lowest_arm-trial.quant);
                    // A timeout permits withdrawal, not a blind
                    // opening. The normal overload retreat still overrides.
                    const bool timed_out=transition.drain && !transition.witness;
                    const double credit=lift/78.03-(timed_out?tripod::tick:0.);
                    const double allow=(held_pressure>0. || timed_out)?
                        std::min(3.*tripod::tick,credit):3.*tripod::tick;
                    for(int k=0;k<3;++k){
                        const double safe=aperture[k]-allow;
                        const double floor=std::min(previous_command[k],std::max(half[2+k],safe));
                        if(load_report.act[k]<floor)load_report.act[k]=floor;
                    }
                }
                // An unloaded digit may not tighten again while its
                // companions recover after loss of traction. All faster
                // release actions and hardware alarms retain priority.
                const bool unwinding=flat && release.station>=0 &&
                    (j==release.station+1 || j==release.station+2) && !release.armed;
                if(unwinding && !reg.active)for(int i=0;i<3;++i)
                    load_report.act[i]=std::min(previous_command[i],load_report.act[i]);
                if(flat && support && touch.useful && !touch.lost &&
                   !reg.active && !bridge.bad && tripod::min3(bridge.smooth)>bridge.band()){
                    const auto& e=reg.model;
                    const double lateral1=e.side[2]-tripod::mu*e.normal[2];
                    const double lateral3=e.side[0]-tripod::mu*e.normal[0];
                    const double baseline=service()/(.003*tripod::radius);
                    constexpr double range=2.*(.45*3.141592653589793/180.);
                    const double aim=range*tripod::bound((lateral1-lateral3)/baseline,1.);
                    const double offset=d->ctrl[7]-palm0;
                    const double velocity=tripod::bound((aim-offset)/(4.*.045),transport*rad);
                    const double change=reacquiring && fresh_share<6 ? 0.:
                                        velocity*tripod::dt*transfer_room;
                    d->ctrl[7]+=change;
                    for(int h:{0,2}){
                        // Never increase squeeze or counter the fast relief.
                        const double relief=std::min(0.,change*9.31/162.82);
                        load_report.act[h]=std::max(.545,load_report.act[h]+relief);
                    }
                }
                if(open_test && flat && !reg.active && !bridge.bad)
                    d->ctrl[7]=palm0+smooth(age/r[1])*(60.*rad-palm0);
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
            // Acquire only while the hand is open. Leave 0.5 seconds of
            // the existing quiet interval before acting on the depth result.
            // The encoder packet is consumed by the optical frontend only.
            // Keep both optical screens unchanged. No image chooses the motion.
            if(open_test && !inspect_open && flat && mark.high && mark.bearing &&
               !reverse_next && !reg.active && !bridge.bad && channel.valid &&
               i+1==N-3*p.sys.hz/4){
                if(!band_view)throw std::runtime_error("missing grip-band observation");
                const double sector=band_view(d->qpos,d->mocap_pos,d->mocap_quat,p.wire.y,j,d->time);
                if(std::isfinite(sector) && sector>=0. && sector<45.){
                    collar_observation=sensor.q[5]+rad*sector;
                    collar_visible=true;
                }
            }
            if(inspect_open && i+1==std::lround((r[1]-.25)/dt) && !reg.active && !bridge.bad){
                if(!choose_view)throw std::runtime_error("missing view selector");
                const int aim=choose_view(d->qpos,start[5]-channel.center,j,d->time);
                if(aim<0 || aim>2)throw std::runtime_error("unknown optical pose");
                center_open=aim!=0;
                if(aim==2){
                    // Mirror an open-hand angle within the original sector.
                    // Do not demand more roll than a regular transfer.
                    const auto* arm=p.servo.m;
                    const double* soft=arm->numeric_data+arm->numeric_adr[mj_name2id(arm,mjOBJ_NUMERIC,"soft_rad")];
                    const double offset=start[5]-channel.center;
                    const double sweep=std::abs(table[release.station*COL+2])*rad;
                    const double endpoint=p.servo.enc->qpos[6]+2.*offset;
                    if(2.*std::abs(offset)<=sweep && std::abs(offset)<=28.*rad &&
                       endpoint>=soft[12]+4.*rad && endpoint<=soft[13]-4.*rad)
                        view_target=channel.center-offset;
                }
            }
            if(inspect_open && i+1==N-p.sys.hz/2 && !reg.active && !bridge.bad){
                if(!depth_camera)throw std::runtime_error("no registered optical channel");
                views=depth_camera(d->qpos,d->mocap_pos,d->mocap_quat,p.wire.y,j,d->time);
                if(views<0)throw std::runtime_error("optical reconstruction failed");
                positive_gap=views==2;
                if(positive_gap)views=0;
            }
            ledger.observe(p,f,j==count-1&&i>=N-3*p.sys.hz);
            if(step%(8*subdiv)==0)ledger.tick(j,d->time,sensor.q,sensor.measured,f,a.goal,a.digits);
            if(mode==2||mode==4||mode==6||delivered)for(int k=0;k<3;k++)d->ctrl[8+k]=a.digits[k];
            if(mode!=0||(consolidate&&!reg.active&&!bridge.bad)){
                const double blend=spread?smooth(age/(.5*r[1])):j>5?1.:0.;
                auto target=channel.command(a.goal,blend);
                if(mode==5 && flat && held_pressure>0. && test.active && !reg.active &&
                   !bridge.bad && channel.valid && mark.samples>=60. && !mark.reject &&
                   mark.minB<=.5*flexion::quant){
                    // Fit the tilt vector to three height residuals. A
                    // small rotation changes a pad height by y*wx-x*wy.
                    tripod::V tilt{};
                    for(int c=0;c<3;++c){
                        const double dh=(mark.cumulative[c]-tripod::avg(mark.cumulative))/mark.samples;
                        tilt=tripod::sum(tilt,tripod::scale(-2.*dh/(3.*tripod::radius),tripod::t[c]));
                    }
                    const double blend_in=smooth(age/(.5*transfer_j::move_s));
                    const double blend_out=transition.drain?smooth((step-transition.trigger)*dt/.6):0.;
                    const double gain=blend_in*(1.-blend_out)*std::min(1.,rad/std::max(1.e-9,tripod::norm(tilt)));
                    Vec pivot{};pivot[2]=42.6;
                    Vec axis{};axis[3]=gain*tilt[0];axis[4]=gain*tilt[1];
                    const auto q=Pose::from(pivot);
                    const auto adjust=q*Pose::from(axis)*q.inverse();
                    const auto t=Pose::from(channel.offset);
                    auto offset=(Pose::from(target)*t.inverse()*adjust*t).values();
                    offset[5]+=2.*M_PI*std::nearbyint((target[5]-offset[5])/(2.*M_PI));
                    target=offset;
                }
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
            // Consume the rearm stamp after a completed drive
            // reaches the intersection of the two pressure laws.
            // This never qualifies a turn, proof, or final opening.
            if(reg.reset>0. && flat && support && !reg.active && !bridge.bad){
                const double load=.003*tripod::radius*tripod::holding_radial*
                                  std::tan(tripod::working_flank());
                if(approach_window.crest-3.*reference.sm>=load)reg.reset=0.;
            }
            release.station=j;
            release.armed=!touch.lost&&!reacquiring&&!redistributed&&close&&rotation>0.&&(zone_original||zone_estimate)&&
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
            const double band=bridge.band();
            const bool robust=reserve_guard.eligible(band);
            const double joint=3.*tripod::mu*.001*tripod::radius*
                 std::max(0.,tripod::avg(reserve_guard.mean)-band)/.120;
            const auto& proof=clamp.challenge;
            const bool work=high_work();
            const bool valid=release.armed && u.observable && u.transfer && u.stable &&
                 u.quiet && !bridge.bad && !reg.active && !proof.violation;
            // Transfer, measured work, the sustained torque test and
            // the simultaneous view are complementary. None can be reused.
            if(!reg.active && (!u.quiet || !u.stable || bridge.bad || proof.violation))denied=true;
            const bool ok=valid && robust && work && attained();
            release.passed=ok && inspect_open && views==1;
            torqued=release.passed;
            vote<<release.station<<','<<step<<','<<valid<<",0,"<<robust<<','<<joint
                <<','<<reserve_guard.balanced(band)<<','<<early_brake<<','<<work<<','<<u.accepted
                <<",0,0,"<<ok<<','<<reversed_sectors<<",0,"<<extra_settle<<",0,"<<attained()
                <<",0,0,0,0,"<<approach_window.crest<<','<<pulse_window.crest<<','<<required_moment()
                <<','<<proof.work<<','<<required_work()<<','<<proof.moving.m<<','<<service()<<','<<planned_extent<<','<<approach_window.n<<','<<pulse_window.n<<'\n';
            vote.flush();
            const auto& h=release.early;const auto& b=release.late;
            proof_state<<j<<','<<release.station<<','<<test.active<<','<<release.armed<<','<<clamp.high.axial<<','<<clamp.high.torque
                       <<','<<clamp.unloaded.axial<<','<<clamp.unloaded.torque<<','<<u.observable<<','<<u.transfer
                       <<','<<u.lever<<','<<u.spread<<','<<u.excess<<','<<u.positive<<','<<u.stable
                       <<','<<u.quiet<<','<<ok<<','<<u.pause<<','<<h.f<<','<<b.f<<','<<h.m<<','<<b.m<<','
                       <<std::max(h.maxerr,b.maxerr)<<','<<flexion::low(clamp.opened.B)<<','
                       <<flexion::top(h.ab)<<','<<flexion::top(b.ab)<<','<<bridge.band()<<'\n';
            proof_state.flush();
            decisions<<j<<','<<release.station<<','<<ok<<",0,"<<valid<<','<<robust
                    <<','<<work<<",0,"<<views<<','<<release.passed<<std::endl;
            pairs<<j<<','<<release.station<<','<<step<<','<<moving_estimate<<','<<reserve_guard.balanced(band)
                 <<",0,"<<work<<','<<ok<<",0,0,"<<release.passed<<std::endl;
            gap_log<<j<<",0,0,"<<positive_gap<<','<<reg.active<<','<<valid<<','<<work<<','<<release.passed<<std::endl;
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
        if(open_test)advance_lift=0.;
        if(open_test && reg.active){
            if(reg.quiet<20. || (reg.reconfigure(mark.advance) && !release.passed))
                denied=true;
        }
        if(denied)
            throw std::runtime_error(reg.quiet>=20.?"guard released":"release not verified");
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
