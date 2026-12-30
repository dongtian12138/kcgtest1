    // One bit per pair of finite starts. Continue on that local overlap
    // until it actually clears. No motion target is conveyed to the arm.
    unsigned int engaged_starts=0;
    envelope::Search exact;
    struct Report {
        int a,b,branches,planes,triangles,removed;
        threaded::Point force;
        double error,twist,chord,zspan,pitch;
    };
    std::array<Report,9> events{};
    int reports=0;
    double original_min=0.;
    bool confirmed=false,checked_order=false;
    static int component(const threaded::Mesh& m,int type,int id){
        int v=type==0?id:type==2?m.e.at(id).a:m.f.at(id).i[0];
        return v/int(m.p.size()/3);
    }
    int group(const threaded::Point& q) const{
        const auto h=q.h;
        if(h.kind==4)return 3*component(A,1,h.a)+component(B,1,h.b);
        return 3*component(A,h.kind,h.a)+component(B,h.kind==0?1:h.kind==1?0:h.kind,h.b);
    }
    double pitch(const threaded::Point& q)const{
        if(q.h.kind!=4)return 0.;
        for(int j=0;j<reports;j++){
            const auto& e=events[j];
            if(e.a*3+e.b==group(q))return e.pitch;
        }
        throw std::runtime_error("missing normal wrench");
    }
    void scan(const threaded::Xform& t){
        threaded::Scene::scan(t);
        reports=0;confirmed=false;original_min=min_d;
        if(!engaged_starts&&min_d>=-legacy_depth)return;
        if(!checked_order){
            for(const threaded::Mesh* m:{&A,&B}){
                if(m->p.size()%3 || m->f.size()%3)throw std::runtime_error("expected three separate starts");
                for(size_t i=0;i<m->f.size();i++)for(int j:m->f[i].i)
                    if(j/(m->p.size()/3)!=i/(m->f.size()/3))throw std::runtime_error("start order");
            }
            checked_order=true;
        }
        if(!cross.active||cross.orphan||cross.active!=cross.projected||cross.active!=cross.covered){
            if(min_d< -legacy_depth)throw std::runtime_error("deep contact without a resolved intersection");
            engaged_starts=0;return;
        }
        // A point projection outside the old domain can request an exact
        // solve, but may never directly apply a deep pressure.
        for(const auto& q:contacts)if(q.d< -legacy_depth)engaged_starts|=1u<<group(q);
        if(!engaged_starts)return;
        for(int key=0;key<9;key++){
            unsigned int bit=1u<<key;
            if(!(engaged_starts&bit))continue;
            exact.radius=lookup_depth;
            if(!exact.solve(*this,key/3,key%3))
                throw std::runtime_error("no separation inside B4 geometric search domain");
            // Keep the same quadrature unit used for a local material patch:
            // at most one twelfth turn and one half pitch. No distant turn
            // or distributed bearing area can be collapsed into this force.
            if(exact.max_radius>2.-2.*std::cos(M_PI/12.) || exact.zspan>7.62/6.)
                throw std::runtime_error("distributed patch outside local separation test");
            const auto q=exact.response(*this);
            if(exact.twist_residual>1.e-6 || !std::isfinite(exact.twist_residual))
                throw std::runtime_error("unrepresented contact couple");
            int n=0,slot=-1;
            for(int i=0;i<int(contacts.size());i++){
                auto& old=contacts[i];
                if(old.d>0.||group(old)!=key)continue;
                if(slot<0)slot=i;
                old=threaded::Point{};++n;
            }
            if(q.d<0.){
                if(slot<0)contacts.push_back(q);else contacts[slot]=q;
            }else engaged_starts&=~bit;
            events[reports++]={key/3,key%3,int(exact.count),exact.used,exact.intersecting,n,q,
                exact.p_error,exact.twist_residual,exact.width,exact.zspan,exact.signed_arm};
        }
        min_d=-cross.depth;
        double deepest=0.;
        for(const auto& q:contacts){
            min_d=std::min(min_d,q.d);
            if(q.h.kind==4)deepest=std::min(deepest,q.d);
            else if(q.d< -legacy_depth)throw std::runtime_error("outside local contact support");
        }
        if(min_d<=-lookup_depth)throw std::runtime_error("independent B4 limit reached");
        confirmed=deepest< -legacy_depth && min_d>=deepest-1.e-9;
    }
