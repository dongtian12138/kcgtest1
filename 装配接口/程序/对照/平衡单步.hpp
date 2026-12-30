    // Retry one pre-solve state in independent MuJoCo contexts. Never advance
    // the active plant, controller state, cable or the contact-history memory.
    void check_projection(){
        const double tick=std::atof(std::getenv("PROJECT_TIME"));
        const double dt=sys.dt;
        if(std::abs(d->time+dt-tick)>.1*dt)return;
        mjData* main=d;
        const auto opt=m->opt;
        std::ofstream out(std::string(std::getenv("J35_LOG"))+"/compare.csv");
        out.precision(17);
        out<<"polished,method,iterations,tolerance,warmstart,imp_ratio,native_iters,solver_nnz,corrector_steps,estimated_N,t_s,group,idx,actual_force_N,before_mm,pre_speed,post_speed,Jqacc_speed,post_gap_um,expected_N,vector_error_N,sliding_error_N,positive_work_J,cone_over_N,true_factor\n";
        for(int polished=0;polished<=1;polished++)for(int choice=0;choice<9;choice++){
            m->opt=opt;
            if(choice==1||choice>4)m->opt.iterations=400;
            if(choice==2||choice==6||choice==7)m->opt.tolerance=1.e-14;
            if(choice==3||choice==7||choice==8)m->opt.disableflags|=mjDSBL_WARMSTART;
            if(choice==4||choice==5||choice==8)m->opt.tolerance=1.e-18;
            if(choice>=5)m->opt.ls_iterations=100;
            d=mj_copyData(nullptr,m,main);
            if(!d)throw std::runtime_error("cannot clone");
            std::vector<double> v0(d->nefc),v1(d->nefc),acc(d->nefc);
            mj_mulJacVec(m,d,v0.data(),d->qvel);
            metal_slip();
            if(polished)balanced_step();else mj_step2(m,d);
            mj_mulJacVec(m,d,v1.data(),d->qvel);
            mj_mulJacVec(m,d,acc.data(),d->qacc);
            if(choice==0){
                if(mj_isSparse(m))throw std::runtime_error("expected dense B4 Jacobian");
                const int n=m->nv,nj=d->nefc;
                std::ofstream mats(std::string(std::getenv("J35_LOG"))+(polished?"/after.bin":"/before.bin"),std::ios::binary);
                std::vector<double> M(n*n);
                mj_fullM(m,M.data(),d->qM);
                auto dump=[&](const double* v,int count){mats.write(reinterpret_cast<const char*>(v),count*sizeof(double));};
                double head[]={dt,double(n),double(nj),double(elastic_start-inside.end)};
                dump(head,4);dump(M.data(),n*n);dump(d->efc_J,n*nj);
                for(const auto* v:{main->qvel,d->qvel,d->qacc,d->qfrc_smooth,d->qfrc_constraint})dump(v,n);
                for(const auto* v:{d->efc_force,d->efc_D,d->efc_aref})dump(v,nj);
                for(int i=inside.end;i<elastic_start;++i){
                    auto& c=d->contact[i];const bool flank=kind[i]==THREAD;
                    const double x[]={double(c.efc_address),c.dist,flank?1.:0.,
                        m->body_mass[m->geom_bodyid[flank?ring_id:plug_id]],c.friction[0]};
                    dump(x,5);
                }
                if(!mats)throw std::runtime_error("failed to save matrix inputs");
            }
            for(int i=inside.end;i<elastic_start;++i){
                auto& z=d->contact[i];auto j=z.efc_address;
                if(j<0||z.dim!=3||(kind[i]!=THREAD&&kind[i]!=STOP))throw std::runtime_error("untracked");
                const bool flank=kind[i]==THREAD;
                const double K=flank?8.e7:1.5e8;
                const double C=.70*std::sqrt(K*m->body_mass[m->geom_bodyid[flank?ring_id:plug_id]]);
                const double g=z.dist+v1[j]*dt;
                const double f=d->efc_force[j]*.001;
                const double predict=std::max(0.,-K*g-C*(v1[j]+std::max(0.,z.dist)/dt))*.001/(flank?12.:32.);
                if(!std::isfinite(f+predict))throw std::runtime_error("nonfinite contact value");
                auto slip=[&](int k){return acc[j+k]-d->efc_aref[j+k]+d->efc_R[j+k]*d->efc_force[j+k];};
                const double err=std::abs(aref0[i]-z.friction[0]*std::hypot(slip(1),slip(2))-d->efc_aref[j])*.001*d->efc_D[j];
                const double proj=std::max(0.,(aref0[i]-acc[j])*.001*d->efc_D[j]);
                auto F=d->efc_force+j;
                const double wp=std::max(0.,(F[1]*v1[j+1]+F[2]*v1[j+2])*dt*1.e-6);
                const double over=std::hypot(F[1],F[2])*.001-z.friction[0]*f;
                const auto iter=d->solver_niter[0];
                out<<polished<<','<<choice<<','<<m->opt.iterations<<','<<m->opt.tolerance<<','<<!(m->opt.disableflags&mjDSBL_WARMSTART)<<','<<m->opt.impratio
                <<','<<iter<<','<<d->solver_nnz[0]<<','<<last_iterations<<','<<last_miss_N<<','<<d->time<<','<<(flank?"thread":"seat")
                <<','<<i<<','<<f<<','<<z.dist<<','<<v0[j]<<','<<v1[j]<<','<<v0[j]+acc[j]*dt<<','<<1000*g<<','<<predict<<','<<std::abs(proj-f)
                <<','<<err<<','<<wp<<','<<over<<','<<d->efc_D[j]<<'\n';
            }
            mj_deleteData(d);d=main;
        }
        m->opt=opt;
    }
