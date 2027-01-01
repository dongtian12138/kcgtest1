// Included inside loom after the discrete-rod variables have been declared.
// This boundary contributes no new observation to the controller. A contact
// impulse acts on both the deformable rod and the CAD body at one world point.
// The rod part uses the time-discrete local Schur factors. The hand part uses
// the unconstrained articulated inverse mass at the beginning of this step.
// The native robot contacts are subsequently advanced in MuJoCo. This is a
// partitioned approximation, not a monolithic constrained dynamics solve.
struct Crossing {
    int body=-1,seg=-1;
    V at{}, offset{}, n{}, t1{},t2{},free{}, impulse{},vel{};
    double gap=0.,s=0.;
    V basis(int j)const{return j==0?n:(j==1?t1:t2);}
};
struct Block {
    M H,B,D,T;
};
struct Boundary {
    // Physical body IDs are not contiguous. When a cable point detaches
    // its previous impulse must be removed even if there are no candidates.
    inline static constexpr int contact_body[]={9,11,12,13,16,17,20,21,22,14,18,23,15};
    static_assert(sizeof(contact_body)/sizeof(int)==strand::parts);
    strand::Near query;
    std::vector<Crossing> cs;
    const strand::Surfaces* surface=nullptr;
    const mjModel* model=nullptr;mjData* md=nullptr;
    const char* outpath=nullptr;
    FILE* out=nullptr;
    double friction=0.;
    Block block[N];M invBase{};
    double dissipation=0.,err=0.,worst=0.;
    int iter=0;
    bool solved=false;
    explicit Boundary(){
        auto path=std::getenv("F_HAND_MESH");
        if(!path)return;
        surface=&strand::data(path);outpath=std::getenv("F_HAND_LOG");
        auto mu=std::getenv("F_HAND_MU");
        if(mu)friction=std::stod(mu);
        if(!outpath||!(friction>=0. && friction<=1.))throw std::runtime_error("hand contact configuration");
        out=std::fopen(outpath,"ab");
        if(!out)throw std::runtime_error("hand contact log");
        cs.reserve(8);
    }
    ~Boundary(){if(out)std::fclose(out);}
    Boundary(const Boundary&)=delete;
    void locate(const V* x,double radius,double fan){
        cs.clear();solved=false;
        if(!surface)return;
        if(N!=32||md==nullptr||model==nullptr)throw std::runtime_error("hand capsule state");
        for(int k=0;k<strand::parts;++k){
            const int id=contact_body[k];
            const double* R=md->xmat+9*id;
            V origin=v3(md->xpos+3*id);
            V local[33];
            for(int j=0;j<=N;++j)local[j]=strand::local(R,1.e3*x[j]-origin);
            // Predictive contact inside a 0.5 mm query band. Strictly
            // positive post-step gaps never receive an impulse.
            query.scan(*surface,k,local,radius,fan,.5,[&](const strand::Pair& q){
                const V delta=strand::global(R,q.radial-q.hand);
                double ell=mag(delta);
                if(!(ell>1.e-7))throw std::runtime_error("hand crossed cable axis");
                Crossing hit;
                hit.body=id;hit.seg=q.seg;hit.gap=.001*q.gap;hit.s=q.s;
                hit.at=.001*(origin+strand::global(R,q.hand));
                hit.offset=hit.at-x[q.seg];
                hit.n=(1./ell)*delta;
                V a=cr(hit.n,std::abs(hit.n[2])>.82?V{1,0,0}:V{0,0,1});
                hit.t1=(1./mag(a))*a;hit.t2=cr(hit.n,hit.t1);
                cs.push_back(hit);
            },32);
        }
    }
    // Response to a line impulse. Eliminate link angular velocities with
    // the original factored quadratic form. No new dynamic state is stored.
    void response(const Fold* sf,const V* dx,int pick,V trial,V& dv,V* dg,V* motion) const{
        V a{},c{};
        int top=pick<0?int(cs.size())-1:pick;
        int low=pick<0?0:pick;
        for(int i=N-1;i>=0;--i){
            const auto& b=block[i];
            c=c+b.T*a;
            for(int j=top;j>=low;--j)if(cs[j].seg==i){
                V p=pick<0?cs[j].impulse:trial;
                a=a-p;c=c-cr(cs[j].offset,p);
            }
            dg[i]=(-1.)*(b.H*c);
            a=a+b.B*dg[i];c=(-1.)*(b.D*dg[i]);
        }
        dv=(-1.)*(invBase*a);
        if(!motion)return;
        V v=dv,w{};
        for(int i=0;i<N;++i){
            const auto& b=sf[i];
            w=b.gv*v+b.gw*w+dg[i];
            for(size_t j=0;j<cs.size();++j)if(cs[j].seg==i)motion[j]=v+cr(w,cs[j].offset);
            v=v+cr(w,dx[i]);
        }
    }
    // Contact mobility is Wrod + J M^-1 J^T, expressed in SI. MuJoCo's
    // length unit in this project is mm. Force and velocity conversions
    // in the second term cancel.
    void solve(Fold* sf,const V* x,const M& root,V& v0,const V& w0,double dt){
        if(cs.empty())return;
        const int n=int(cs.size()),k=3*n;
        V dx[N],v=v0,w=w0;
        for(int i=0;i<N;++i){
            dx[i]=x[i+1]-x[i];
            const auto& b=sf[i];
            w=b.gv*v+b.gw*w+b.g;
            for(auto& p:cs)if(p.seg==i)p.free=v+cr(w,p.offset);
            v=v+cr(w,dx[i]);
        }
        mj_comPos(model,md);
        int nv=model->nv;
        std::vector<double> J(k*nv,0.);
        bool need=false;
        for(int i=0;i<n;++i){
            auto& p=cs[i];
            V at=1.e3*p.at;
            double* jac=J.data()+3*i*nv;
            mj_jac(model,md,jac,nullptr,at.data(),p.body);
            V vi{};
            for(int j=0;j<3;++j)vi[j]=.001*mju_dot(jac+j*nv,md->qvel,nv);
            p.free=p.free-vi;p.vel=p.free;
            if(p.gap+dt*dot(p.free,p.n)<0.)need=true;
        }
        if(!need){
            for(const auto& p:cs)if(p.gap<0.)solved=true;
            err=0.;worst=0.;dissipation=0.;iter=0;return;
        }
        mj_makeM(model,md);mj_factorM(model,md);
        std::vector<double> G(k*nv),invJ(k*nv),A(k*k),u(k),imp(k,0.),speed(k);
        for(int i=0;i<n;++i)for(int j=0;j<3;++j){
            int r=3*i+j;
            V base=cs[i].basis(j);
            for(int h=0;h<nv;++h){
                double t=0.;
                for(int b=0;b<3;++b)t+=base[b]*J[(3*i+b)*nv+h];
                G[r*nv+h]=t;
            }
            u[r]=dot(base,cs[i].free);
        }
        mj_solveM(model,md,invJ.data(),G.data(),k);
        invBase=root;
        std::vector<V> q(n);
        V dv{},dg[N];
        for(int col=0;col<k;++col){
            int h=col/3;
            response(sf,dx,h,cs[h].basis(col%3),dv,dg,q.data());
            for(int r=0;r<k;++r)A[k*r+col]=dot(cs[r/3].basis(r%3),q[r/3])+mju_dot(G.data()+r*nv,invJ.data()+col*nv,nv);
        }
        double asym=0.,scale=0.;
        for(int i=0;i<k;++i){
            if(!(A[i*k+i]>0.))throw std::runtime_error("nonpositive cable mobility");
            for(int j=0;j<k;++j){
                asym=std::max(asym,std::abs(A[i*k+j]-A[j*k+i]));scale=std::max(scale,std::abs(A[i*k+j]));
            }
        }
        worst=asym/(scale+1.e-16);
        if(!(worst<1.e-7))throw std::runtime_error("asymmetric cable mobility");
        // Inelastic unilateral update. Normal impulse and post-step
        // gap are complementary. The tangential impulse is the disk
        // projection for the measured sliding velocity in that plane.
        speed=u;
        auto add=[&](int j,double delta){
            imp[j]+=delta;
            for(int r=0;r<k;++r)speed[r]+=A[r*k+j]*delta;
        };
        err=0.;iter=0;
        for(;iter<120;++iter){
            double update=0.;
            for(int r=0;r<k;r+=3){
                double dn=std::max(-imp[r],-(speed[r]+cs[r/3].gap/dt)/A[k*r+r]);
                add(r,dn);
                const double h=A[(r+1)*k+r+1]+A[(r+2)*k+r+2];
                double t=imp[r+1]-speed[r+1]/h,y=imp[r+2]-speed[r+2]/h;
                const double mag=std::hypot(t,y),bound=friction*imp[r];
                if(mag>bound&&mag>0.){t*=bound/mag;y*=bound/mag;}
                double da=t-imp[r+1],db=y-imp[r+2];
                add(r+1,da);add(r+2,db);
                update=std::max({update,std::abs(dn)*A[k*r+r],std::hypot(da,db)*h});
            }
            if(update<1.e-8)break;
        }
        dissipation=0.;
        for(int i=0;i<n;++i){
            int r=3*i;auto& p=cs[i];
            p.impulse=imp[r]*p.n+imp[r+1]*p.t1+imp[r+2]*p.t2;
            p.vel=speed[r]*p.n+speed[r+1]*p.t1+speed[r+2]*p.t2;
            const double fn=dot(p.impulse,p.n);
            double normal=p.gap+dt*speed[r];
            err=std::max(err,fn>1.e-12?std::abs(normal):std::max(0.,-normal));
            if(fn<-1.e-12||mag(cr(p.impulse,p.n))>friction*fn+1.e-12)throw std::runtime_error("outside hand friction cone");
            dissipation-=.5*dot(p.impulse,p.free+p.vel);
        }
        response(sf,dx,-1,{},dv,dg,nullptr);
        v0=v0+dv;
        for(int i=0;i<N;++i)sf[i].g=sf[i].g+dg[i];
        solved=true;
    }
    void apply(const mjModel* m,mjData* d,bool orbit){
        if(!surface)return;
        // The orbital field refreshes every mobile body before this call.
        if(!orbit)for(int id:contact_body)std::fill_n(d->xfrc_applied+6*id,6,0.);
        if(!solved)return;
        const double dt=m->opt.timestep;
        for(auto& p:cs){
            if(mag(p.impulse)<1.e-15 && p.gap>=0.)continue;
            V force=(1./dt)*p.impulse;
            V hand=(-1.e3)*force;
            const V lever=1.e3*p.at-v3(d->xipos+3*p.body);
            const V torque=cr(lever,hand);
            auto dst=d->xfrc_applied+6*p.body;
            for(int j=0;j<3;++j){dst[j]+=hand[j];dst[3+j]+=torque[j];}
            // Row contains independent impulse-pair and point location
            // evidence. Mechanical forces in N, moments in N m, gaps in m.
            double o[40]={d->time,dt,double(p.body),double(p.seg),p.s,p.gap,dot(force,p.n),mag(cr(force,p.n))};
            put(o+8,p.at);put(o+11,p.n);put(o+14,force);put(o+17,.001*hand);
            put(o+20,1.e-6*torque);put(o+23,.001*v3(d->xipos+3*p.body));
            put(o+26,p.free);put(o+29,p.vel);o[32]=p.gap+dt*dot(p.vel,p.n);
            o[33]=err;o[34]=worst;o[35]=iter;o[36]=friction;o[37]=dissipation;o[38]=double(cs.size());o[39]=mag(p.impulse);
            if(std::fwrite(o,sizeof(o),1,out)!=1)throw std::runtime_error("hand contact ledger");
        }
    }
};
