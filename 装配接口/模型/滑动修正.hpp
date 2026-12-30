    #define J35_RESOLVE_METAL
    // De Saxce correction in MuJoCo acceleration units. A difference form
    // avoids subtracting a full tangential speed during static friction.
    std::vector<double> aref0, jac_acc;
    int last_iterations=0;
    double last_miss_N=0.;
    void metal_slip(){
        last_iterations=0;last_miss_N=0.;
        if(inside.end>=elastic_start)return;
        aref0.resize(elastic_start);jac_acc.resize(d->nefc);
        bool active=false;
        for(int i=inside.end;i<elastic_start;++i){
            const auto& z=d->contact[i];
            if((kind[i]!=THREAD&&kind[i]!=STOP)||z.dim!=3)continue;
            const int j=z.efc_address;active=true;
            aref0[i]=d->efc_aref[j];
            if(z.friction[0]!=z.friction[1])throw std::runtime_error("anisotropic metal friction");
            d->efc_aref[j]-=z.friction[0]*std::hypot(d->efc_aref[j+1],d->efc_aref[j+2]);
        }
        if(!active)return;
        // Zero iterations use only previous velocity. Further corrections do not
        // advance state, the actuator, elastic memory or wire.
        constexpr int max_iter=J35_SLIP_COUNT;
        if(!max_iter)return;
        mj_fwdActuation(m,d);mj_fwdAcceleration(m,d);
        for(int iter=0;iter<max_iter;++iter){
            mj_fwdConstraint(m,d);
            mj_mulJacVec(m,d,jac_acc.data(),d->qacc);
            double sum=0.;
            for(int i=inside.end;i<elastic_start;++i){
                const auto& z=d->contact[i];
                if((kind[i]!=THREAD&&kind[i]!=STOP)||z.dim!=3)continue;
                const int j=z.efc_address;
                auto sliding=[&](int k){
                    return jac_acc[j+k]-d->efc_aref[j+k]+d->efc_R[j+k]*d->efc_force[j+k];
                };
                const double want=aref0[i]-z.friction[0]*std::hypot(sliding(1),sliding(2));
                const double delta=want-d->efc_aref[j];
                // An open normal constraint outside the cone even for
                // zero correction cannot affect this pressure residual.
                const double margin=jac_acc[j]-aref0[i]-z.friction[0]*std::hypot(
                  jac_acc[j+1]-d->efc_aref[j+1],jac_acc[j+2]-d->efc_aref[j+2]);
                if(margin<=0.||d->efc_force[j]>0.)sum+=.001*std::abs(delta)*d->efc_D[j];
                d->efc_aref[j]+=delta;
            }
            last_iterations=iter+1;last_miss_N=sum;
            if(sum<1.e-4)break;
        }
    }
