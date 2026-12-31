"""Terminal controller: make progress, put a bounded load through one
grip, and inspect its transfer after opening. No count-based success,
no angle-to-travel substitution, no simulation pose, per-case logic or
past grants. Existing trial actions, force supervisor and evaluator stay."""
from 支点 import *
from 续到撤手 import once

def swap(s,a,b,text):
    i=s.index(a);j=s.index(b,i);return s[:i]+text+s[j:]
def one_grip(s):
    limit=read(OUT/'标尺.json')['reference_Nm']
    a='    std::ofstream vote(std::string(log)+".qualification");'
    s=once(s,a,'''    // Samples of resisted torque while driving, not the commanded
    // angle or any internal contact quantity. Do not carry a peak into
    // the next grip or splice the two windows across their pause.
    struct LoadTest {
        double m[12]{},sum=0.,crest=0.;
        int n=0;
        void sample(double torque){
            sum+=torque-m[n%12];m[n%12]=torque;
            if(++n>=12)crest=std::max(crest,sum/12.);
        }
    };
    LoadTest approach_window{},pulse_window{};
    constexpr double fixture_reference='''+format(limit,'.6f')+''';
'''+a)
    s=once(s,'observed_decrease,delta_load_N','observed_decrease,delta_load_N,approach_peak_Nm,pulse_peak_Nm,required_Nm,actual_work_J,required_J,moving_Nm,reference_Nm')
    s=swap(s,'    auto high_work=[&](){','    if(at<0||at>=count)', '''    auto required_moment=[&](){return fixture_reference+3.*std::hypot(reference.sm,reference.sm);};
    auto attained=[&](){return std::max(approach_window.crest,pulse_window.crest)>required_moment();};
    auto service=[&](){return last_unload[7]*.001+3.*reference.sm;};
    auto required_work=[&](){
        const auto& p=clamp.challenge;
        return service()*(std::max(0.,p.start-p.settled.q)+.20)*rad;
    };
    auto high_work=[&](){
        const auto& proof=clamp.challenge;
        return proof.active && proof.moving.m>service() && proof.work>required_work();
    };
''')
    s=swap(s,'    // defer the first permission until a second independent grip','    std::ofstream decisions','')
    s=once(s,'    int verification=-1,views=-2;','    int views=-2;')
    s=once(s,'    bool gap_deferred=false,positive_gap=false;','    bool positive_gap=false;')
    s=once(s,'    int shoulder=-1,previous_work=-1;','    int shoulder=-1;')
    s=swap(s,'    std::vector<double> scheduled;','        // The axial registration has finished', '''    // One continuous, sensed maneuver per grasp.
    for(int j=at;j<count;j++){
''')
    s=once(s,'            views=-2;positive_gap=false;moving_estimate=0.;reserve_guard={};early_brake=false;motion.begin();',
            '''            approach_window={};pulse_window={};
            views=-2;positive_gap=false;moving_estimate=0.;reserve_guard={};early_brake=false;motion.begin();''')
    s=swap(s,'        if(j==verification && (mode!=6','        const bool close=','')
    s=once(s,'        if(open_test){N+=p.sys.hz;release.reset();}', '''        if(open_test){N+=p.sys.hz;release.reset();}
        // Observe from the cable-sector midpoint, after the actual lift.
        // Never move a loaded hand just to repair a missing camera view.
        const bool inspect_open=open_test && release.armed && !reg.active && !bridge.bad &&
                       provisional.transfer && provisional.observable && high_work() &&
                       reserve_guard.eligible(bridge.band()) && attained();
        double view_time=0.;
        if(inspect_open){
            for(int k=0;k<count;k++)if(table[k*COL]==8.)view_time=table[k*COL+1];
            if(view_time<=0.||!channel.valid)throw std::runtime_error("no cable view");
            N+=std::lround(view_time/dt);
        }''')
    s=once(s,'                        test.observe(F,T,packet.roll,bridge.raw);',
             '''                        pulse_window.sample(T);
                        test.observe(F,T,packet.roll,bridge.raw);''')
    s=once(s,'                inputs.sample(packet);','''                if(support && r[2]>0. && age>build_time)approach_window.sample(packet.moment-reference.ref_m);
                inputs.sample(packet);''')
    a='                else if(r[7]!=0.)a.goal[5]=start[5]+ramp*(window_start-start[5]);'
    s=once(s,a,a+'''
                else if(inspect_open && age>r[1] && !reg.active && !bridge.bad)
                    a.goal[5]=start[5]+smooth((age-r[1])/view_time)*(channel.center-start[5]);''')
    s=swap(s,'            if(open_test && i+1==N-p.sys.hz/2 &&','                if(!depth_camera)', '''            if(inspect_open && i+1==N-p.sys.hz/2 && !reg.active && !bridge.bad){
''')
    s=swap(s,'            // Repeated proof compares','            const double band=bridge.band();','')
    s=swap(s,'            const bool retest=confirm_once;','            const auto& h=release.early;', '''            // Transfer, measured work, the sustained torque test and
            // the simultaneous view are complementary. None can be reused.
            const bool ok=valid && robust && work && attained();
            release.passed=ok && inspect_open && views==1;
            torqued=release.passed;
            vote<<release.station<<','<<step<<','<<valid<<",0,"<<robust<<','<<joint
                <<','<<reserve_guard.balanced(band)<<','<<early_brake<<','<<work<<','<<u.accepted
                <<",0,0,"<<ok<<','<<reversed_sectors<<",0,"<<extra_settle<<",0,"<<attained()
                <<",0,0,0,0,"<<approach_window.crest<<','<<pulse_window.crest<<','<<required_moment()
                <<','<<proof.work<<','<<required_work()<<','<<proof.moving.m<<','<<service()<<'\\n';
            vote.flush();
''')
    s=swap(s,'            const bool ordinary=verification>=0','        if(zero_window){','''            decisions<<j<<','<<release.station<<','<<ok<<",0,"<<valid<<','<<robust
                    <<','<<work<<",0,"<<views<<','<<release.passed<<std::endl;
            pairs<<j<<','<<release.station<<','<<step<<','<<moving_estimate<<','<<reserve_guard.balanced(band)
                 <<",0,"<<work<<','<<ok<<",0,0,"<<release.passed<<std::endl;
            gap_log<<j<<",0,0,"<<positive_gap<<','<<reg.active<<','<<valid<<','<<work<<','<<release.passed<<std::endl;
        }
''')
    s=swap(s,'        if(verification>=0 && j==verification-2','        if(j>=3)channels.application','')
    s=swap(s,'    bool next_supported_test=', '    bool reverse_next=', '    int extra_settle=0;\n')
    s=swap(s,'    bool confirm_once=', '    for(int i=0;i<count;i++){', '    bool early_brake=false,abort_clear=false;\n')
    s=s.replace('changed_support=false;extra_settle=0;', 'extra_settle=0;')
    s=s.replace('            changed_support=test.active&&next_supported_test;\n','')
    s=swap(s,'                // Re-seat only within one pawl pitch','                if(brake_start>=0.)',"""                if(support && brake_start<0. && brake_time>0. &&
                   (jam>=.10 || reserve) && moving+brake_time<r[1])brake_start=moving;
""")
    s=swap(s,'                    // Once the normal moving sample has ended,','                    const double v=std::clamp((f[2]-demand)', '                    const double demand=test.target;\n')
    s=swap(s,'        if(reject_traction && open_test)','        if(abort_clear && open_test)','')
    s=s.replace('        if(uncertain)throw std::runtime_error("transfer inconclusive");\n','')
    return s
