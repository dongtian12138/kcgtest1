// Inside coupling namespace. Use the actual joint frame, without touching actuator state.
struct Inside {
    int start=0,thrust=0,end=0,loss=-1;
    double cap_Nmm=0.,previous_loss=0.;
    double face_sliding_moment(mjData*d)const{return loss<0?0.:.001*d->efc_force[loss];}
    double coefficient[16]{};
#ifdef J599_PREFLEX
    // Spin is the only sliding coordinate at the gear. A thrust face has
    // two diametrically opposite sample points, with half its stiffness each.
    // k in kg mm / (s^2 mm), the angular coefficient includes the radius^2.
    static constexpr double spin_k=.35*6000.*1000.*article::cam_radius*article::cam_radius;
    static constexpr double pad_k=.35*.5*80000.*1000.;
    void save_stretch(const mjModel*m,mjData*d)const{
        if(m->nuserdata!=5 || end-thrust!=4)throw std::runtime_error("friction history layout");
        d->userdata[0]=loss<0?0.:-d->efc_force[loss]/spin_k;
        for(int k=thrust;k<end;k++){
            const auto&z=d->contact[k];
            d->userdata[1+k-thrust]=z.dim!=3?0.:-d->efc_force[z.efc_address+2]/pad_k;
        }
    }
#elif defined(TE_PREFLEX)
    // Six blade tips share the standalone gear's 72000 N mm/rad at the
    // reference radius. Each has a two-dimensional Coulomb disk.
    static constexpr double blade_k=72000.*1000./(6.*article::cam_radius*article::cam_radius);
    static constexpr double pad_k=.35*.5*80000.*1000.;
    void save_stretch(const mjModel*m,mjData*d)const{
        if(m->nuserdata!=16 || thrust-start!=6 || end-thrust!=4)
            throw std::runtime_error("blade history layout");
        for(int i=start;i<thrust;i++){
            const auto&z=d->contact[i];
            for(int k=1;k<=2;k++)d->userdata[2*(i-start)+k-1]=-d->efc_force[z.efc_address+k]/blade_k;
        }
        for(int i=thrust;i<end;i++){
            const auto&z=d->contact[i];
            d->userdata[12+i-thrust]=z.dim!=3?0.:-d->efc_force[z.efc_address+2]/pad_k;
        }
    }
#endif
    void add(const mjModel* m,mjData* d){
        using namespace article;
        start=thrust=end=d->ncon;loss=-1;cap_Nmm=0.;
        if(m->nq!=24||m->jnt_range[2*(m->njnt-2)+1]<half)return;
        if(m->opt.solver!=mjSOL_NEWTON||m->opt.cone!=mjCONE_ELLIPTIC)throw std::runtime_error("sleeve requires elliptic Newton constraints");
        const int core=mj_name2id(m,mjOBJ_GEOM,"thread_bound"),ring=mj_name2id(m,mjOBJ_GEOM,"nut_bound");
        const Pose ref=Pose::body(d,m->geom_bodyid[core])*Pose{R3{-1.,0.,0.,0.,1.,0.,0.,0.,-1.},V3{}};
        const double play=d->qpos[22],x=half-play,phi=d->qpos[23];
        const double u=phi/base_per_radian-std::floor(phi/base_per_radian);
        auto elastic=[&](V3 p,V3 normal,double depth,double N,double mu){
            if(!(N>0.)||depth<=1.e-10)return;
            if(d->ncon-start>=16)throw std::runtime_error("clutch slots");
            coefficient[d->ncon-start]=1000.*N/depth;
            append(m,d,core,ring,ref.apply(p),map3(ref.r,normal),-depth,mu);
        };
        if constexpr(deutsch){
            // Two interleaved tracks, three captured tangential dual blades.
            // Each reaction comes from an FE equilibrium and the envelope gradient.
            for(int j=0;j<2;j++){
                double t=u+.5*j;t-=std::floor(t);
                const double l=t*(sizeof(drive)/sizeof(drive[0])-1);
                double lift=at(drive,l),F=at(drive,l,1),grad=at(drive,l,2);
                double f=1./std::hypot(1.,grad/cam_radius);
                for(int i=0;i<3;i++){
                    const double a=phi+i*(2.*pi/3.);
                    const V3 p=radial(cam_radius,a,-(j?te_z1:te_z0)-x);
                    const V3 n=plus(radial(f,a,0.),radial(-f*grad/cam_radius,a+.5*pi,0.));
                    elastic(p,n,lift*f,F/f,clutch_mu);
                }
            }
        }else{
            // Axial washer under a moving face ring, eliminated at quasi-static balance.
            double dh=cam_height/(u<ramp?ramp*base_per_radian:-(1.-ramp)*base_per_radian);
            double h=cam_height*std::min(u/ramp,(1.-u)/(1.-ramp));
            double total=preload+x+h,l=(total-wave0)*wavei;
            if(l>sizeof(wave)/sizeof(wave[0])-1+1.e-6)throw std::runtime_error("washer table range");
            double tv=at(wave,l,1);
            double ledge=stop_k*std::max(0.,-x-stop_clear-tv);
            double deriv=wavei*(at(wave,l+.25,1)-at(wave,l-.25,1))*2.;
            double F=at(wave,l)-ledge*deriv;
            // Exact tangent work of the axially floating plate. The concentric
            // sleeve hinge leaves ONE slip coordinate. The plate can move
            // axially relative to the sleeve; play velocity is not tooth slip.
            // For u=dh/r and a common Coulomb coefficient the two sliding
            // efforts are F*r*(u +/- mu)/(1 -/+ mu*u). Put their midpoint in
            // the coupled spring force and their half-width in a scalar dry
            // friction constraint, so all sticking moments remain available.
            const double u0=dh/cam_radius;
            const double den=1.-clutch_mu*clutch_mu*u0*u0;
            if(!(den>0.))throw std::runtime_error("self wedging cam");
            cap_Nmm=F*cam_radius*clutch_mu*(1.+u0*u0)/den;
            dh=dh*(1.+clutch_mu*clutch_mu)/den;
            const double f=1./std::hypot(1.,dh/cam_radius);
            for(int i=0;i<3;i++){
                const double a=phi+i*(2.*pi/3.);
                const V3 p=radial(cam_radius,a,-20.89-h);
                elastic(p,radial(-f*dh/cam_radius,a+.5*pi,f),total*f,F/(3.*f),0.);
                if(ledge>0.)elastic(radial(19.5,a,-18.4),{0.,0.,-1.},ledge/stop_k,ledge/3.,0.);
            }
        }
        thrust=d->ncon;
        // The concentric hinge has no relative tilt: two opposite samples reproduce
        // the same axial and torsional work as the full thrust circle. Keep the open
        // gaps in the solve. They carry zero force while a time step remains clear.
        for(double sign : {-1.,1.}){
            const double gap=half-sign*play;
            const double s=deutsch?(sign>0.?19.96:21.49):(sign>0.?15.95:17.80);
            for(int j=0;j<2;j++){
                auto p=radial(collar,(j+.5)*pi,-s-sign*.5*gap);
                coefficient[d->ncon-start]=.5*80000.*1000.;
                append(m,d,core,ring,ref.apply(p),map3(ref.r,{0.,0.,-sign}),gap,gap>0.?0.:bearing_mu,.00065);
            }
        }
        end=d->ncon;
        if constexpr(!deutsch){
            previous_loss=m->dof_frictionloss[m->nv-1];
            if(previous_loss!=0.)throw std::runtime_error("unexpected independent ring friction");
            m->dof_frictionloss[m->nv-1]=1000.*cap_Nmm;
        }
#ifdef TE_PREFLEX
        if(m->nuserdata!=16||thrust-start!=6||end-thrust!=4)throw std::runtime_error("blade layout");
        for(int i=start;i<end;i++){
            auto&con=d->contact[i];if(con.dim!=3)continue;
            V3 n=v3(con.frame),axis=map3(ref.r,{0.,0.,1.});
            V3 e{};
            if(i<thrust)e=cross(axis,n);
            else{
                V3 r=ref.inverse().apply(v3(con.pos));r[2]=0.;
                e=map3(ref.r,r);
            }
            mju_normalize3(e.data());
            auto t=cross(n,e);mju_normalize3(t.data());e=cross(t,n);
            std::copy_n(e.data(),3,con.frame+3);
            std::copy_n(t.data(),3,con.frame+6);
        }
#endif
        // The slide and spin constrain radial relative velocity identically to zero.
        // Put that null direction on a separate tangent instead of mixing it into both.
        if constexpr(!deutsch){
            for(int i=start;i<end;i++){
                auto& con=d->contact[i];
                if(con.dim!=3)continue;
                V3 r=ref.inverse().apply(v3(con.pos));r[2]=0.;
                auto e=map3(ref.r,r);mju_normalize3(e.data());
                V3 n=v3(con.frame);
                auto t=cross(n,e);mju_normalize3(t.data());
                e=cross(t,n);
                std::copy_n(e.data(),3,con.frame+3);
                std::copy_n(t.data(),3,con.frame+6);
            }
        }
    }
    double target(const mjData*d,int i)const{return -coefficient[i-start]*d->contact[i].dist;}
    void tune(mjModel*m,mjData*d){
        if(cap_Nmm>0.){
            // Data contain the loss rows after mj_makeConstraint. Restore
            // the source parameter before forward dynamics or any checkpoint.
            m->dof_frictionloss[m->nv-1]=previous_loss;
            for(int j=0;j<d->nefc;j++)if(d->efc_type[j]==mjCNSTR_FRICTION_DOF&&d->efc_id[j]==m->nv-1){loss=j;break;}
            if(loss<0)throw std::runtime_error("no angular loss constraint");
            const int j=loss;const double dt=m->opt.timestep;
            auto*kb=d->efc_KBIP+4*j;
#ifdef J599_PREFLEX
            if(m->nuserdata!=5)throw std::runtime_error("friction history absent");
            const double R=1./(spin_k*dt*dt);
            d->efc_pos[j]=d->userdata[0];
#else
            const double R=1.e-5;
#endif
            d->efc_R[j]=R;d->efc_D[j]=1./R;
            d->efc_diagApprox[j]=R*kb[2]/(1.-kb[2]);kb[0]=0.;kb[1]=1./dt;
#ifdef J599_PREFLEX
            kb[0]=1./(dt*dt*kb[2]);
#endif
        }
        for(int i=start;i<end;i++){
            mjContact&z=d->contact[i];int j=z.efc_address;
            if(j<0||d->efc_type[j]!=(z.dim==1?mjCNSTR_CONTACT_FRICTIONLESS:mjCNSTR_CONTACT_ELLIPTIC))throw std::runtime_error("missing clutch contact");
            // Backward-Euler compliance. f = max(0,-k(g+dt*v+dt^2*a)).
            // R has inverse mass units. K*I=1/dt^2, B=1/dt, no hidden preload.
            const double dt=m->opt.timestep;
            const double Rn=1./(coefficient[i-start]*dt*dt);
#ifdef J599_PREFLEX
            const double Rt=1./(pad_k*dt*dt);
            if(i>=thrust&&z.dim==3)d->efc_pos[j+2]=d->userdata[1+i-thrust];
#elif defined(TE_PREFLEX)
            const double Rt=1./((i<thrust?blade_k:pad_k)*dt*dt);
            if(i<thrust){
                if(z.dim!=3)throw std::runtime_error("missing blade contact");
                for(int k=1;k<=2;k++)d->efc_pos[j+k]=d->userdata[2*(i-start)+k-1];
            }else if(z.dim==3)d->efc_pos[j+2]=d->userdata[12+i-thrust];
#else
            const double Rt=.001;
#endif
            for(int k=0;k<z.dim;k++){
                const double rr=k?Rt:Rn;
                d->efc_R[j+k]=rr;d->efc_D[j+k]=1./rr;
                auto* kb=d->efc_KBIP+4*(j+k);
                kb[0]=k?0.:coefficient[i-start]*Rn/kb[2];kb[1]=1./dt;
#ifdef J599_PREFLEX
                if(i>=thrust&&k==2)kb[0]=1./(dt*dt*kb[2]);
#elif defined(TE_PREFLEX)
                if(k&&(i<thrust||k==2))kb[0]=1./(dt*dt*kb[2]);
#endif
                d->efc_diagApprox[j+k]=rr*kb[2]/(1.-kb[2]);
            }
            z.mu=z.friction[0]*std::sqrt(Rt/Rn);
        }
    }
