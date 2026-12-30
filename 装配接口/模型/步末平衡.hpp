    // At the final iterate the native implicit integrator advances from
    // (f_smooth + J'lambda), not from the optimization variable a.
    // Polish a only when this difference would perturb the metal law.
    // r = f_smooth + J^T lambda - M a  (kg mm / s^2 in translation).
    // ||D_n J_n M^{-1} r||_1 / 1000 measures the 1-step change in
    // the unilateral spring/damper loads, in N, prior to truncation.
    // Geometry, material laws and controller commands are unchanged.
    std::vector<double> hess,ma,rhs,step_delta,jar,draw,dx;
    double projection_residual(){
        const int n=m->nv;
        ma.resize(n);rhs.resize(n);step_delta.resize(n);jar.resize(d->nefc);
        mj_mulM(m,d,ma.data(),d->qacc);
        for(int x=0;x<n;x++)rhs[x]=d->qfrc_smooth[x]+d->qfrc_constraint[x]-ma[x];
        mj_solveM(m,d,step_delta.data(),rhs.data(),1);
        mj_mulJacVec(m,d,jar.data(),step_delta.data());
        double total=0.;
        for(int i=inside.end;i<elastic_start;i++){
            const int a=d->contact[i].efc_address;
            if(a<0)throw std::runtime_error("missing contact in velocity check");
            const double bound=.001*std::abs(jar[a])*d->efc_D[a];
            if(!std::isfinite(bound))throw std::runtime_error("invalid force projection");
            total+=bound;
        }
        return total;
    }
    void balance(){
        if(inside.end>=elastic_start)return;
        // 1/100 of the outer sliding-load iteration tolerance.
        constexpr double tol=1.e-6;
        if(projection_residual()<=tol)return;
        if(mj_isSparse(m))throw std::runtime_error("requires dense reduced model");
        const int nv=m->nv;
        hess.resize(nv*nv);draw.resize(nv);
        auto update=[&](){
            mj_mulJacVec(m,d,jar.data(),d->qacc);
            mju_subFrom(jar.data(),d->efc_aref,d->nefc);
            mj_constraintUpdate(m,d,jar.data(),nullptr,1);
            return projection_residual();
        };
        double remaining=update();
        for(int j=0;j<6 && remaining>tol;j++){
            // Exact Hessian of the current local contact mode.
            mj_fullM(m,hess.data(),d->qM);
            for(int a=0;a<d->nefc;a++){
                const int state=d->efc_state[a];
                if(state!=mjCNSTRSTATE_QUADRATIC&&state!=mjCNSTRSTATE_CONE)continue;
                const auto* c=state==mjCNSTRSTATE_CONE?d->contact+d->efc_id[a]:nullptr;
                const int size=c?c->dim:1;
                const auto* J=d->efc_J+a*nv;
                for(int i=0;i<size;i++){
                    if(c)mju_mulMatTVec(ma.data(),J,c->H+i*size,size,nv);
                    else mju_scl(ma.data(),J,d->efc_D[a],nv);
                    for(int q=0;q<nv;q++)if(J[i*nv+q]!=0.)
                        mju_addToScl(hess.data()+q*nv,ma.data(),J[i*nv+q],nv);
                }
                a+=size-1;
            }
            if(mju_cholFactor(hess.data(),nv,mjMINVAL)!=nv)throw std::runtime_error("singular polish");
            mju_cholSolve(step_delta.data(),hess.data(),rhs.data(),nv);
            mju_copy(draw.data(),d->qacc,nv);
            // Try a full Newton step. Backtrack on a contact-mode change.
            double prev=remaining;
            dx=step_delta;
            double scale=1.;
            for(int line=0;line<=6;line++,scale*=.5){
                mju_addScl(d->qacc,draw.data(),dx.data(),scale,nv);
                remaining=update();
                if(remaining<prev)break;
            }
            if(!(remaining<prev)){
                mju_copy(d->qacc,draw.data(),nv);update();break;
            }
        }
    }
    void balanced_step(){
        if(inside.end>=elastic_start){mj_step2(m,d);return;}
        mj_fwdActuation(m,d);mj_fwdAcceleration(m,d);mj_fwdConstraint(m,d);
        balance();
        mj_sensorAcc(m,d);mj_checkAcc(m,d);
        if(m->opt.enableflags&mjENBL_FWDINV)mj_compareFwdInv(m,d);
        if(m->opt.integrator==mjINT_IMPLICITFAST || m->opt.integrator==mjINT_IMPLICIT)mj_implicit(m,d);
        else mj_Euler(m,d);
    }
