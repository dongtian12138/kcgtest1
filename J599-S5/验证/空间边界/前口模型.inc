    // A second triangle pair protects the smooth inlet ring if a tilted
    // shell catches a crest. Independent of working flank engagement.
    threaded::Scene inlet;
    bool inlet_ready=false;
    int inlet_first=0,inlet_after=0;
    double inlet_clear=1.e6;
    void build_inlet(){
        // Exact outer-thread mesh A. Revolve the plain front band in the
        // same pitch mesh frame as B, not in the gripper's world frame.
        inlet.A=mesh.A;
        std::stringstream binary(std::ios::in|std::ios::out|std::ios::binary);
        constexpr int arcs=720,profile=5;
        const double rs[profile][2]={{21.0693,1.5494},{22.14,1.5494},{22.20,1.6094},
                                     {22.20,5.8800},{21.0693,5.8800}};
        auto integer=[&](int i){binary.write(reinterpret_cast<const char*>(&i),4);};
        integer(arcs*profile);integer(2*arcs*profile);
        for(int j=0;j<arcs;++j){
            const double a=j*(2.*M_PI/arcs);
            for(const auto& v:rs){
                const double xyz[3]={-v[0]*std::cos(a),v[0]*std::sin(a),-v[1]-article::half};
                binary.write(reinterpret_cast<const char*>(xyz),24);
            }
        }
        for(int j=0;j<arcs;++j)for(int i=0;i<profile;++i){
            int u=j*profile+i,v=((j+1)%arcs)*profile+i;
            int w=((j+1)%arcs)*profile+(i+1)%profile,r=j*profile+(i+1)%profile;
            integer(u);integer(v);integer(w);integer(u);integer(w);integer(r);
        }
        inlet.B.read(binary);inlet_ready=true;
    }
    void front_rim(const threaded::Xform& pose){
        inlet_first=inlet_after=d->ncon;inlet_clear=1.e6;
        // Conservative projection bounds. The radial support includes
        // the inward sag of the tessellated bore between samples.
        const auto centre=pose.unmap({});
        const double c=-pose.z.z,l=std::hypot(pose.z.x,pose.z.y);
        const double lateral=std::hypot(centre.x,centre.y);
        const double low=1.5494+article::half,high=5.88+article::half;
        const double radial=21.0693*std::cos(M_PI/720.)*std::abs(c)-high*l-lateral;
        const double outer=lateral-22.2-high*l;
        const double distal=centre.z+std::min(low*c,high*c)-22.2*l;
        const double proximal=centre.z+std::max(low*c,high*c)+22.2*l;
        if(radial>20.5359+inlet.skin || outer>20.5359+inlet.skin ||
           distal>-.254+inlet.skin || proximal< -9.116-inlet.skin)return;
        if(!inlet_ready)build_inlet();
        inlet.scan(pose);
        if(inlet.cross.orphan||inlet.cross.active!=inlet.cross.projected||
           inlet.cross.active!=inlet.cross.covered)
            throw std::runtime_error("unresolved smooth inlet pair");
        if(inlet.min_d< -inlet.penetration)throw std::runtime_error("inlet outside local contact law");
        inlet_clear=inlet.min_d;
        const auto nut=tf(ring);
        for(const auto& c0:inlet.contacts)if(c0.d<inlet.skin){
            if(std::abs(c0.n.norm2()-1.)>1.e-7 || !std::isfinite(c0.d))throw std::runtime_error("inlet normal");
            // An artificial rear closure is interior to the continuous
            // shell. It must never be taken as a face bearing actual load.
            if(-c0.p.z-article::half>5.88-.0001 && c0.n.z>.40 && c0.d<0.)
                throw std::runtime_error("rim rear boundary outside domain");
            const int j=d->ncon;
            add(OTHER,ring_id,to3(nut.map(c0.p)),to3(nut.rot(c0.n)),c0.d,mu,inlet.skin,thread_time_s);
            screw_arm[j]=0.;
        }
        inlet_after=d->ncon;
    }
    void log_inlet()const{
        if(inlet_after==inlet_first)return;
        const char* file=std::getenv("J599_INLET_TRACE");
        if(!file||!*file)return;
        double normal=0.,moment=0.,worst=0.,back=0.;
        for(int i=inlet_first;i<inlet_after;++i){
            const auto&z=d->contact[i];const int j=z.efc_address;
            if(j<0)throw std::runtime_error("unresolved front row");
            normal+=.001*d->efc_force[j];
            worst=std::min(worst,z.dist);
            for(int a=0;a<z.dim;a++)moment+=d->efc_force[j+a]*d->efc_J[(j+a)*m->nv+m->nv-1]*1.e-6;
            if(d->efc_force[j]>0.){
                auto r=ring.inverse().apply(v3(z.pos));back=std::max(back,-r[2]-article::half);
            }
        }
        auto* fp=std::fopen(file,"ab");
        if(!fp)throw std::runtime_error("inlet audit open");
        const double record[6]={d->time,double(inlet_after-inlet_first),worst,normal,moment,back};
        auto count=std::fwrite(record,8,6,fp);std::fclose(fp);
        if(count!=6)throw std::runtime_error("inlet audit write");
    }
