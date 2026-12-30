// Work on a private copy of a single, already assembled time step. The
// solver keeps all contact references fixed, including stick/slip history.
// Units are kg, mm, s internally and N in the exported contact columns.
void check_alternative(mjData* fresh,mjData* normal,bool apply){
    const int n=m->nv,jz=n-2;
    const double dt=m->opt.timestep;
    const int ne=fresh->nefc;
    d=fresh;
    auto file=std::fopen(std::getenv("J35_POLISH_TRACE"),"w");
    if(!file)throw std::runtime_error("cannot open isolated probe");
    std::fprintf(file,"mode,it,try,alpha,bound_N,root_misfit,full_misfit_2,cone_contacts,changed_rows,native_mm,balance_mm,normal_N,local_error_N,residual_N,slip_cone_excess_N\n");
    std::vector<double> unit(n),u(n),mt(n),base_acc(n);
    std::vector<int> first_state(d->efc_state,d->efc_state+ne);
    std::vector<double> aref(d->efc_aref,d->efc_aref+ne);
    unit[jz]=1.;
    mj_solveM(m,d,u.data(),unit.data(),1);
    if(!(u[jz]>0.))throw std::runtime_error("invalid axial mobility");
    auto label=[&](const char* group,int it,int test,double coefficient){
        double bound=projection_residual();
        double err=mju_dot(rhs.data(),step_delta.data(),n);
        const double native=d->qpos[m->nq-2]+dt*(d->qvel[jz]+dt*d->qacc[jz]);
        const double after=native+dt*dt*step_delta[jz];
        double normal_sum=0.,excess=0.;
        auto axial=[](double z){return 80000.*std::max(0.,std::abs(z)-article::half);};
        int nc=0,changes=0;
        for(int i=0;i<ne;i++){
            if(d->efc_aref[i]!=aref[i])throw std::runtime_error("reference changed");
            changes+=first_state[i]!=d->efc_state[i];
            nc+=d->efc_state[i]==mjCNSTRSTATE_CONE;
        }
        for(int i=first;i<elastic_start;i++){
            const auto &c=d->contact[i];
            int k=c.efc_address;
            double N=.001*d->efc_force[k];normal_sum+=N;
            if(c.dim==3)excess=std::max(excess,.001*std::hypot(d->efc_force[k+1],d->efc_force[k+2])-c.friction[0]*N);
        }
        std::fprintf(file,"%s,%d,%d,%.17g,%.17g,%.17g,%.17g,%d,%d,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g\n",
            group,it,test,coefficient,bound,step_delta[jz],err,nc,changes,native,after,normal_sum,
            std::abs(normal_sum-axial(native)),std::abs(normal_sum-axial(after)),excess);
        return bound;
    };
    auto recompute=[&](){
        mj_mulJacVec(m,d,jar.data(),d->qacc);
        mju_subFrom(jar.data(),d->efc_aref,ne);
        mj_constraintUpdate(m,d,jar.data(),nullptr,1);
        return projection_residual();
    };
    label("native",-1,0,0.);
    // Copy the production loop verbatim, inserting passive measurements.
    auto audit_original=[&](){
        @LOOP@
    };
    audit_original();
    label("production",-1,0,0.);
    for(int i=0;i<n;i++)if(d->qacc[i]!=normal->qacc[i])throw std::runtime_error("production acceleration differs");
    for(int i=0;i<ne;i++)if(d->efc_force[i]!=normal->efc_force[i])throw std::runtime_error("production reaction differs");
    auto search=[&](const std::vector<double>&direction,int it,const char*name){
        mju_copy(base_acc.data(),d->qacc,n);
        mj_mulM(m,d,mt.data(),direction.data());
        double lo=0.,energy=mju_dot(mt.data(),direction.data(),n);
        double slope=mju_dot(rhs.data(),direction.data(),n);
        if(!(energy>0.)||!std::isfinite(slope))throw std::runtime_error("invalid line search");
        double hi=slope/energy,best=0.,merit=std::abs(slope);
        // Projected derivative is monotone along either sign, even across
        // friction mode boundaries. The mass Hessian provides a bracket.
        for(int k=0;k<65;k++){
            double t=k?.5*(lo+hi):hi;
            if(k&&(t==lo||t==hi))break;
            mju_addScl(d->qacc,base_acc.data(),direction.data(),t,n);
            recompute();
            double value=mju_dot(direction.data(),rhs.data(),n);
            if(std::abs(value)<merit){best=t;merit=std::abs(value);}
            if(value*slope>0.)lo=t;else hi=t;
            if(value==0.)break;
        }
        mju_addScl(d->qacc,base_acc.data(),direction.data(),best,n);
        recompute();
        return label(name,it,0,best);
    };
    search(u,0,"axial");
    // Restart at the unchanged production iterate. Do not silently
    // substitute a scalar projection for the entire coupled balance.
    mju_copy(d->qacc,normal->qacc,n);recompute();
    for(int j=0;j<18;j++){
        @HESSIAN@
        dx=step_delta;
        double rem=search(dx,j,"full");
        if(rem<1.e-8 || mju_dot(rhs.data(),step_delta.data(),n)<1.e-23)break;
    }
    label("selected",-1,0,0.);
    if(apply){
        mju_copy(normal->qacc,d->qacc,n);
        mj_mulJacVec(m,normal,jar.data(),normal->qacc);
        mju_subFrom(jar.data(),normal->efc_aref,ne);
        mj_constraintUpdate(m,normal,jar.data(),nullptr,1);
    }
    if(std::fclose(file)!=0)throw std::runtime_error("close probe");
    d=normal;
}
