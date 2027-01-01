// Same-build snapshots at a completed action boundary. Nothing uses a stored
// answer to choose an action. No pointers, live ABI object or mjData dump.
#pragma once
struct Memory {
    int step=0;
    bool torqued=false, engaged=false;
    double largest=0.;
    bool recover=false;
    Vec grasp_pose{};
    double gain_z=0., z_origin=0., z_reference=0., sweep=0., return_z=0.;
    int tests=0;
    bool sample_height=false;
    std::array<double,30> recent{};
    unsigned long recorded=0;
    double open_twist=0.;
    bool lifted=false;
    bool last_climb=false;
    double loss_angle=0.;
    across::Feed history{};
    across::Bearing reference{};
    tripod::Supervisor supervisor{};
    tripod::Rim mark{};
};
struct Station {
    std::fstream stream;
    bool loading;
    Station(const std::string& path,bool read):loading(read){
        stream.exceptions(std::ios::failbit|std::ios::badbit);
        stream.open(path,std::ios::binary|(read?std::ios::in:(std::ios::out|std::ios::trunc)));
    }
    template<class T> void values(T* a,size_t n){
        static_assert(std::is_trivially_copyable_v<T> && !std::is_pointer_v<T>);
        if(loading)stream.read(reinterpret_cast<char*>(a),n*sizeof(T));
        else stream.write(reinterpret_cast<const char*>(a),n*sizeof(T));
    }
    template<class ...T> void fields(T&... x){(values(&x,1),...);}
    void expect(int number){
        int stored=number;
        fields(stored);
        if(stored!=number)throw std::runtime_error("incompatible checkpoint");
    }
    void dynamics(const mjModel* model,mjData* data){
        auto spec=mjSTATE_INTEGRATION;
        std::vector<double> v(mj_stateSize(model,spec));
        expect(int(v.size()));
        if(!loading)mj_getState(model,data,v.data(),spec);
        values(v.data(),v.size());
        if(loading)mj_setState(model,data,v.data(),spec);
    }
    template<class Engine> void random(Engine& e){
        // The normal distribution has a saved variate as well as the RNG.
        std::ostringstream s;
        if(!loading)s<<e.rng<<' '<<e.normal;
        std::string text=s.str();
        uint32_t n=text.size();
        fields(n);
        if(!n || n>32000)throw std::runtime_error("PRNG checkpoint size");
        text.resize(n);values(text.data(),n);
        if(loading){
            std::istringstream in(text);
            if(!(in>>e.rng>>e.normal))throw std::runtime_error("invalid PRNG state");
        }
    }
    void cache(threaded::Scene& s){
        // Rebuild the velocity-independent geometric caches at their original
        // anchor transforms. Every future distance still uses the current pose.
        auto last=s.frame,outer=s.center,mid=s.middle.at,inner=s.shortlist.at,tiny=s.sleeping.at;
        int active=s.builds>0,slow=s.sleeping.updates>0;
        // Discard a stale sleeping anchor in BOTH the original and restarted
        // snapshots. It must never enter a comparison when the list is invalid.
        if(!slow)tiny={};
        fields(active,slow,last,outer,mid,inner,tiny);
        if(loading){
            if(active){
                s.frame=outer;s.build();
                s.frame=mid;s.select(s.middle,s.list,.030);
                s.frame=inner;s.select(s.shortlist,s.middle.ids,.004);
                if(slow){s.frame=tiny;s.select(s.sleeping,s.shortlist.ids,.0003);}
            }
            s.frame=last;
        }
    }
    void visit(int action,Plant& p,Memory& seq,Act& a,Sensor& samples,Digitizer& wrist,double* out,transducer::RootBridge& daq,flexion::Channel& bridge,transfer_j::Handoff& release,transfer_j::Test& test,flexion::Flow& flow){
        expect(0x4c425236);expect(action);expect(p.sys.hz);
        dynamics(p.m,p.d);
        auto& arm=p.servo;
        dynamics(arm.m,arm.enc);
        values(p.wire.y,loom::SIZE);
        fields(arm.home,arm.absolute,arm.wrist,arm.target,arm.peak_vel,arm.peak_tracking,
               arm.peak_tilt,arm.min_margin,arm.peak_err,arm.clipped,p.mu);
        // Serialize explicit fields, without struct padding.
        fields(seq.step,seq.torqued,seq.engaged,seq.largest,seq.recover,seq.grasp_pose,seq.gain_z,
               seq.z_origin,seq.z_reference,seq.sweep,seq.return_z,seq.tests,seq.sample_height,
               seq.recent,seq.recorded,seq.open_twist,seq.lifted,seq.last_climb,seq.loss_angle);
        auto& ref=seq.reference;
        fields(ref.loaded_grips,ref.ref_f,ref.ref_m,ref.sf,ref.sm,ref.repeat,ref.was_low,ref.prior_turn,ref.excess,ref.opened,ref.references,ref.maximum,ref.run_sigma,ref.digit_error);
        if(ref.rest.n)throw std::runtime_error("reference checkpoint inside tare");
        auto& history=seq.history;
        fields(history.mean,history.var,history.anchor,history.span,history.elastic,history.last_angle,
               history.last_sd,history.probe_radius,history.at_stop.z,history.at_stop.roll,
               history.at_stop.force,history.at_stop.moment,history.pending,history.forward,history.path,history.path_var);
        fields(seq.supervisor,seq.mark);
        fields(a.dt,a.goal,a.digits,a.carried,a.low,a.bias,a.zero,a.origin);
        random(samples);random(wrist);
        random(daq);
        fields(daq.state,daq.gain,daq.offset,daq.integral,daq.digital,daq.pending,daq.phase,daq.frame,daq.scale);
        fields(bridge.zero,bridge.ss,bridge.mean0,bridge.sigma,bridge.raw,bridge.smooth,bridge.n,bridge.last,bridge.ready,bridge.bad);
        fields(flow.accepted,flow.origin,flow.seen,flow.visible,flow.loading,flow.worst,flow.n,flow.excluded);
        fields(release.station,release.armed,release.passed);
        auto window=[&](transfer_j::Window& x){fields(x.n,x.f,x.m,x.q,x.maxerr,x.B,x.ab);};
        window(release.early);window(release.late);
        fields(test.enabled);
        for(auto *z:{&test.high,&test.unloaded})fields(z->n,z->f,z->m,z->axial,z->torque);
        auto& g=test.challenge;
        fields(g.active,g.violation,g.target,g.room,g.travel,g.start,g.prev,g.prev_m,g.work,g.n);
        window(g.moving);window(g.settled);window(test.opened);
        fields(test.opening,test.last,test.relief);
        fields(samples.heading,samples.first,samples.bias,samples.q,samples.measured,samples.sum,
               wrist.codes,wrist.digital,wrist.applied,wrist.max_change);
        for(auto* q:{&samples.frames,&samples.positions}){
            expect(int(q->size()));values(q->data(),q->size());
        }
        cache(p.mesh);
        values(out,COL*action);
        expect(0x4a424433);
        if(loading)p.mesh.engaged_starts=0;
        if(loading?stream.rdbuf()->sgetc()!=EOF:p.mesh.engaged_starts!=0){
            expect(0x4A333501);
            fields(p.mesh.engaged_starts);
            if(p.mesh.engaged_starts>511)throw std::runtime_error("invalid active start mask");
        }
        if(loading && stream.peek()!=EOF)throw std::runtime_error("checkpoint trailing bytes");
        stream.close();
    }
};
