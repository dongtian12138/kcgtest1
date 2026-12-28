#include <memory>
#include <cstdlib>
// Direct continuation. Never command the nut, the plug, or the joint for play.
#include "plant.hpp"
#include "ledger.hpp"
#include "check.hpp"
#include "retention.hpp"
#include <fstream>
#include <sstream>
namespace mating {
constexpr int COL=24;
inline double smooth(double v){v=std::clamp(v,0.,1.);return v*v*v*(10.+v*(-15.+6.*v));}
// The first three attempts are the low-thrust group. Persistent
// outward motion on each of them admits one back-off. It is done
// INSIDE the original grasp arc. A controller decision can be rebuilt
// after restart from the completed stroke flags, without any true pose.
struct StartRecovery {
    std::array<double,COL> stroke{};
    double shift=0.;
    void choose(const double* plan,const double* history,int current,int mode,const double*& row){
        if(current<=1 || plan[COL+12]==0.)return;
        if(mode!=6 && (mode!=3 || row[7]==0.))return;
        const double* first=nullptr;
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
        for(int j=0;j<24;j++)out<<",q"<<j;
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
        out<<','<<d->qpos[22]<<','<<d->qpos[23]<<','<<d->qpos[6]<<','<<p.wire.y[10]<<','<<p.wire.y[8];
        for(int h=0;h<2;h++)for(int k=0;k<3;k++)out<<','<<(h?d->ctrl[8+k]:d->qpos[8+k*2+(k==2)]);
        for(auto xyz:{row.body,row.ring})for(auto x:xyz)out<<','<<x;
        for(int k=0;k<3;k++)out<<','<<row.body[k]+row.ring[k];
        for(int k=0;k<3;k++)out<<','<<d->ctrl[8+k]-d->qpos[8+k*2+(k==2)];
        for(const auto& g:row.group){
            out<<','<<g.n<<','<<g.normal<<','<<(g.n?g.gap:0.);
            for(auto u:{g.force,g.moment})for(double z:u)out<<','<<z;
        }
        out<<','<<p.mesh.min_d<<','<<p.mesh.list.size()<<','<<p.servo.min_margin<<','<<p.pack.wet;
        for(auto& u:p.pack.stats)out<<','<<u.active<<','<<u.blocks<<','<<u.max_mm<<','<<u.pressure<<','<<u.loss<<','<<u.couple;
        for(int i=0;i<24;i++)out<<','<<d->qpos[i];
        out<<'\n';
    }
};
#include "station.hpp"
void execute(Plant& p,Trial& trial,const std::vector<float>& residual,const double* table,int count,
    double* out,int stride,const char* log,int fast,int at,const char* source,const char* mesh,int options){
    auto* d=p.d;
    Record rec(log);
    separating::Cylinder::Scoped scope(p.filter,p.m,d,!std::getenv("KCG_ORIGINAL"));
    const double dt=p.sys.dt;
    Act a{dt};
    for(int k=0;k<3;k++)a.digits[k]=d->ctrl[8+k];
    Digitizer wrist(trial);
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
    if(options!=5)throw std::runtime_error("invalid policy");
    const bool use_feed=true, use_proof=false;
    const double* last_unload=nullptr;
    double nominal_clamp=0.;
    for(int i=0;i<count;i++){
        const auto* row=table+COL*i;
        if(row[0]==11.)last_unload=row;
        if(row[0]==4.)nominal_clamp=row[2];
    }
    if(use_proof&&(!last_unload||nominal_clamp<=0.))throw std::runtime_error("missing proof limits");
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
    auto& [step,torqued,engaged,largest,recover,grasp_pose,gain_z,z_origin,z_reference,
           sweep,return_z,tests,sample_height,recent,recorded,open_twist,lifted,last_climb,loss_angle,history]=memory;
    auto twist_mean=[&](){
        double x=0.;for(double a:recent)x+=a;
        return x/recent.size();
    };
    a.dt=1./240.;

    if(at<0||at>=count)throw std::runtime_error("action out of range");
    if(at)Station(source,true).visit(at,p,memory,a,sensor,wrist,out);
    // The handoff can be earlier or later than the nominal free motion.
    // Save only the increment of the requested trajectory here. It is
    // never reconstructed from actual shell depth or from a contact flag.
    bool beyond_nominal=false,short_motion=false;
    for(int j=at;j<count;j++){
        const auto* r=table+COL*j;
        auto* m=out+COL*j;
        int mode=int(r[0]),N=std::lround(r[1]/dt);
        if((torqued && mode<7) || (!torqued && mode>=7)){m[0]=-1.;continue;}
        StartRecovery rescue;
        if(!torqued)rescue.choose(table,out,j,mode,r);
        if(mode==6 || (mode==9 && j>0 && table[COL*(j-1)]==6)){
            std::string key=std::string(log)+".at_"+std::to_string(j);
            Station(key,false).visit(j,p,memory,a,sensor,wrist,out);
        }
        if(mode==4&&!engaged)open_twist=twist_mean();
        if(mode==3 && r[9]>0.){
            // A residual resisting moment already present at rest suggests
            // that starting against the same preload may jam the first tooth.
            if(recorded<recent.size())throw std::runtime_error("short grip baseline");
            // Even with a low torque at rest, a reaction at least one
            // nominal half-stroke of the nut float early merits the same
            // short pilot lift. A full turn against crossed teeth can lock.
            if(!short_motion && twist_mean()-open_twist<r[9]){m[0]=-1.;continue;}
            lifted=true;
            z_origin=sensor.q[2]; // Preserve the contact-free encoder datum before asking for a lift.
        }
        if(mode==6&&!engaged){
            engaged=true;if(!lifted)z_origin=sensor.q[2];z_reference=a.goal[2];
            // The approach changed the axial grasp position for the first turn only.
            // Set the following heights with respect to the neutral, loaded grip.
            if(lifted && j>=1 && table[COL*(j-1)]==3 && table[COL*(j-1)+10]>0.){
                const double off=table[COL*(j-1)+11]>0. ? out[COL*(j-1)+19] : table[COL*(j-1)+4];
                z_reference-=off;
            }
        }
        if(mode==6){grasp_pose=a.goal;recover=false;}
        // A previous loaded turn with no resolved feed is a request to
        // regrasp and probe. The retained output slots below contain only
        // the stop reason and encoder displacement, never a simulated depth.
        bool probe=false;
        if(mode==6 && r[19]>0. && tests>0){
            for(int k=j-1;k>=0;--k) if(table[COL*k]==6){
                const auto prev=out+COL*k;
                probe=prev[0]==6. && prev[18]<=r[14]+1e-8 && prev[19]<=-r[14]+1e-8;
                break;
            }
        }
        const double thrust=probe?r[19]:r[3];
        if(mode==7)mode=2;
        if(mode==9)mode=0;
        if(mode==10)mode=3;
        if(mode==11)mode=5;
        // A shift toward positive wrist roll leaves less room for a
        // positive pre-rotation (negative q7) during the first open move.
        // Only the joint encoder and model travel are read, before motion.
        double pre=r[7];
        if(trial.axis_shift_deg>0. && mode==3 && !engaged && r[7]>0.) {
            const auto* fk=p.servo.m;
            const double* soft=fk->numeric_data+fk->numeric_adr[mj_name2id(fk,mjOBJ_NUMERIC,"soft_rad")];
            const double q7=p.servo.enc->qpos[6];
            const double room=(q7-soft[12])/rad;
            pre=std::clamp(room-4.,0.,r[7]);
        }
        Vec start=a.goal;
        auto old=a.digits;
        double load=a.carried;
        across::TurnSummary inputs{};
        across::Proof check{};
        rewind_sense::History backoff;
        rewind_sense::Estimate reverse;
        bool guided=false, zone_estimate=false,zone_original=false;
        const int operation=int(r[0]);
        double stable=0.,loss=0.,back_push=0.;
        double initial_resistance=0.,early_resistance=0.;
        bool early_peak=false,early_retreat=false;
        bool opposed_at_start=false;
        double pull=0.,drag_peak=0.;
        bool following=false;
        const double held_start=sensor.q[2], twist_start=sensor.q[5];
        double advance=0.,rotation=0.,jam=0.;
        ledger.phase={};
        m[1]=d->time;
        m[11]=1.e6;m[12]=1.e6;m[13]=1.e6;
        for(int i=0;i<N;i++){
            p.step(a.carried);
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
            const auto& f=a.low;
            bool stop=false;
            const auto packet=across::Packet::from(sensor.q,f);
            const bool delivered=(step%(8*subdiv)==0);
            if(mode==6&&delivered&&!check.active){
                inputs.sample(packet);
                if(r[2]<0.)backoff.sample(packet.roll,sensor.measured[5]*.001);
            }
            if(mode==1){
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
                for(int k=0;k<3;k++)a.digits[k]=old[k]+ramp*(r[k+2]-old[k]);
                a.carried=load+ramp*(r[5]-load);
            }else if(mode==3 && r[11]>0.){
                // Observations are held, quantized packets. Take a short
                // pilot lift. Only extend on a held-back, tensile grip.
                const double shift=sensor.q[2]-held_start;
                const double drag=std::abs(f[5]-open_twist);
                pull=max(pull,-f[2]);
                drag_peak=max(drag_peak,drag);
                const bool moved=shift>=.20-1e-8;
                const double base=r[4]*smooth(age/r[12]);
                if(age<=r[12]+1e-10){
                    a.goal[2]=start[2]+base;
                    // Do not repeat the lift across the entire float stroke
                    // when handoff already required the extra axial search.
                    if(age+1e-10>=r[12] && (beyond_nominal || moved || f[2]>=0. || drag<=r[9])){
                        stop=true;m[0]=1.;
                    }
                }else{
                    // The first two bins merely identify motion. During a
                    // breakaway the arm can move while the opposite flank
                    // still takes load. Use the nominal float stroke to bound
                    // the retraction, and wait through four filter constants.
                    if(shift+1e-8>=r[11])following=true;
                    if(!following)
                        a.goal[2]=start[2]+r[4]+(r[11]-r[4])*smooth((age-r[12])/r[13]);
                    const bool relaxed=following && moved && -f[2]<=.5*pull && drag<=.5*drag_peak;
                    stable=relaxed?stable+dt:0.;
                    if(stable>=.18){m[0]=9.;stop=true;}
                    else if(i+1==N)m[0]=10.;
                }
                m[18]=shift;m[19]=a.goal[2]-start[2];
            }else if(mode==3){
                // Tool-centred rotation or translation, increments only.
                for(int k=0;k<6;k++)a.goal[k]=start[k]+ramp*(k==5?pre:r[k+2])*(k>=3?rad:1.);
                if(sample_height && r[7]!=0.){
                    a.goal[2]=start[2]+ramp*(return_z+r[8]-start[2]);
                    if(recover)for(int k:{0,1,5})a.goal[k]=start[k]+ramp*(grasp_pose[k]-start[k]);
                }else if(recover && r[7]!=0.) {
                    // Back to the last grasp pose with open fingers after climbing.
                    for(int k:{0,1,2,5})a.goal[k]=start[k]+ramp*(grasp_pose[k]+(k==2?r[8]:0.)-start[k]);
                }
                if(rescue.shift!=0.)
                    a.goal[5]=start[5]+ramp*(grasp_pose[5]+rescue.shift-start[5]);
            }else if(mode==4){
                // Use only the driven finger output encoders and the known command.
                for(int k=0;k<3;k++){
                    const double actual=quant(d->qpos[8+k*2+(k==2)],.0005);
                    const double gap=d->ctrl[8+k]-actual;
                    const double speed=std::clamp((r[2]-gap)*18.,-.035,r[3]);
                    a.digits[k]=std::clamp(a.digits[k]+dt*speed,r[4]-(k==1?.095:0.),r[5]-(k==1?.095:0.));
                }
            }else if(mode==8){
                a.goal[5]=start[5]*(1.-ramp);
            }else if(mode==6&&check.active){
                if(check.update(step,dt,delivered,packet,a.goal,a.digits,rotation)){
                    stop=true;torqued=check.decision==1;
                    if(!torqued){recover=true;m[0]=6.;}
                }
            }else if(mode==6){
                // Inward speed is a compliant servo on wrist reaction.
                // The screw lead supplies a feed-forward velocity, never a position constraint.
                const double u=std::clamp(age/r[1],0.,1.);
                double speed=r[2]*30.*u*u*(1.-u)*(1.-u)/r[1];
                a.goal[5]=start[5]-rad*r[2]*ramp;
                double v=std::clamp(r[9]*(7.62/360.)*speed+(thrust-f[2])*r[4],-r[5],r[5]);
                rotation=r[2]*ramp;
                a.goal[2]-=dt*v;
                sample_height=r[16]>0.;
                if(sample_height){
                    // A short stroke of axial compliance is possible around a
                    // coarse grasp. No accumulated feed-through on slipping turns.
                    const double expected=use_feed?history.prediction(rotation,r[16]):
                        std::min(r[16],(sweep+rotation)*7.62/360.);
                    const double center=z_reference-expected;
                    a.goal[2]=std::clamp(a.goal[2],center-r[17],center+r[17]);
                }
                for(int k=0;k<2;k++)a.goal[k]+=dt*r[6]*(f[k]-.55*(a.goal[k]-start[k]));
                const double moved=held_start-sensor.q[2];
                advance=std::max(advance,moved);
                largest=std::max(largest,gain_z+moved);
                // A sustained outward movement during forward rotation is loss of
                // purchase. Disengage before rewinding and retry from the same height.
                loss=(advance-moved>r[12]&&r[12]>0.)?loss+dt:0.;
                // A rise of torsion alone also occurs on a pawl tooth.
                // Look for coexisting axial reaction and lag during a loaded turn.
                const bool stalled=advance-moved>=r[14]-1.e-8 || f[2]>=r[13]+r[15];
                stable=(f[5]>r[7]&&f[2]>=r[13]&&stalled)?stable+dt:0.;
                if(r[18]>0.){
                    // An episode of sustained resistance before axial travel is
                    // just a regrasp. Near the expected end, confirm on another
                    // stroke with the same finger preload. Exclude unladen rewinds.
                    zone_original=z_origin-held_start+advance>=r[11];
                    zone_estimate=use_feed && history.lower()>=r[11];
                    const bool zone=zone_original || zone_estimate || tests>0;
                    if(f[5]>r[7] && f[2]>r[13] && speed>r[20])jam+=dt;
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
                    if(loss>.12 || jam>=r[8]){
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
                if(stop&&torqued){
                    // A measurement suggesting a substantial turn is grounds to re-grasp,
                    // never permission to let go. B tests only an otherwise eligible release.
                    check.candidate=int(m[0]);
                    if(use_feed && rotation>0. && inputs.unresolved_motion()){
                        check.decision=-6;torqued=false;recover=true;m[0]=6.;
                    }else if(use_proof){
                        torqued=false;
                        if(check.begin(step,N-i-1,dt,r,last_unload,nominal_clamp,rotation,int(m[0]),packet,a.goal,a.digits))
                            stop=false;
                        else{recover=true;m[0]=6.;}
                    }
                }
            }else if(mode==5){
                // Unload while the jaws still surround the nut. If the measured
                // thrust falls through the free-hand level do not pull on it.
                const double v=std::clamp((f[2]-r[2])*r[3],-r[4],r[4]);
                a.goal[2]=std::clamp(a.goal[2]+dt*v,start[2],start[2]+r[5]);
                // On the final release only, unload the axial spring but
                // avoid putting the wrist in reverse. A wrist encoder lag
                // must not turn into an unwinding velocity on the outer loop.
                if(r[7]>0.){
                    const double lag=(a.goal[5]-sensor.q[5])/rad;
                    const double forward=std::clamp((r[7]-f[5])*r[8]+lag,0.,r[9]);
                    a.goal[5]=max(start[5]-rad*r[10],a.goal[5]-rad*dt*forward);
                }
                stable=(std::abs(f[2]-r[2])<=r[6])?stable+dt:0.;
                if(stable>=.15&&age>=.25){m[0]=7.;stop=true;}
            }else if(mode!=0)throw std::runtime_error("unknown action");
            ledger.observe(p,f,j==count-1&&i>=N-3*p.sys.hz);
            if(step%(8*subdiv)==0)ledger.tick(j,d->time,sensor.q,sensor.measured,f,a.goal,a.digits);
            if(mode==2||mode==4||check.ran)for(int k=0;k<3;k++)d->ctrl[8+k]=a.digits[k];
            if(mode!=0 && !p.servo.update(d->ctrl,a.goal))throw std::runtime_error("arm travel");
            m[2]=age;m[3]=-((p.socket_inv*p.body).p[2]);m[4]=d->qpos[22];m[5]=d->qpos[23]/rad;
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
        rec.out.flush();
        ledger.phase.output(j,mode,ledger.log);
        if(j==count-1&&ledger.end.n)ledger.end.output(-1,mode,ledger.log);
        ledger.log.flush();
        if(mode==1) {
            m[19]=start[2]-a.goal[2];
            beyond_nominal=m[19]>=r[2]-1.e-8;
            short_motion=m[19]<=r[2]-.5;
        }
        if(mode==6){
            if(m[0]!=4.)last_climb=false;
            if(!recover && rotation>=0.)gain_z+=held_start-sensor.q[2];
            if(m[0]!=4. && rotation>=0.)sweep+=rotation;
            if(check.active || (check.ran && a.digits!=check.grip))throw std::runtime_error("proof incomplete");
            const auto endpoint=across::Packet::from(sensor.q,a.low);
            const double proof_angle=check.ran?inputs.last.roll-endpoint.roll:0.;
            if(use_feed){
                if(rotation<0.)reverse=backoff.resolve(inputs.feed(),.001*trial.white_moment,trial.quant);
                history.close_turn(inputs,rotation,m[0]!=4.&&rotation>=0.,r[16],r[17],proof_angle,reverse);
                history.at_stop=endpoint;
            }
            if(sample_height)return_z=z_reference-(use_feed?history.center(0.):std::min(r[16],sweep*7.62/360.));
            if(!recover&&!torqued)tests=0;
            m[16]=rotation;m[17]=sweep;m[18]=advance;m[19]=held_start-sensor.q[2];
            m[20]=z_origin-held_start+advance;m[21]=jam;m[22]=tests;m[23]=return_z;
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
        }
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
    if(engaged&&!torqued)throw std::runtime_error("rotation exhausted");
    if(verbose)std::cerr<<"pilot_pairs "<<p.filter.pass<<" separated "<<p.filter.hit<<"\n";
    if(verbose)std::cerr<<"mesh calls "<<p.mesh.samples<<" rebuild "<<p.mesh.builds<<" pair "<<p.mesh.pair_time<<" calc "<<p.mesh.scan_time<<" count "<<p.mesh.tested<<'\n';
}
}
extern "C" int screw(mjModel* m,mjData* d,mjModel* k,mjData* enc,double* wire,const char* line,
    const float* noise,int number,const double* seq,int count,double* output,int stride,const char* trace,
    const char* mesh,int fast,int insert,int at,const char* source,int options,char* message){
    try{
      using namespace mating;
      Plant p(m,d,k,enc,wire,mesh);p.insert=insert;
      Trial item(line);
      std::vector<float> residual(noise,noise+number);
      execute(p,item,residual,seq,count,output,stride,trace,fast,at,source,mesh,options);
      return 0;
    }catch(std::exception& e){
      std::snprintf(message,512,"%s",e.what());return -1;
    }
}
