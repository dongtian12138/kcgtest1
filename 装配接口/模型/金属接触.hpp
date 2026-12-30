    // Backward Euler for a compressible metal interface. Working distances
    // are in mm, rigid masses in kg. K [kg/s^2] = K [N/mm] * 1000.
    // lambda = max(0, -K*g - (K*dt+C)*v_next - C*max(g,0)/dt)
    // for the pure normal problem. The cone projects onto feasible forces.
    // No damping is incurred during the part of a step before contact.
    // A proximity margin only makes candidates available. It is not a spring.
    void metal_rows(){
        const double dt=sys.dt;
        const double mt=m->body_mass[m->geom_bodyid[ring_id]];
        const double mc=m->body_mass[m->geom_bodyid[plug_id]];
        for(int i=inside.end;i<elastic_start;i++){
            if(kind[i]!=THREAD && kind[i]!=STOP)continue;
            auto& z=d->contact[i];const int j=z.efc_address;
            if(j<0||d->efc_type[j]!=(z.dim==1?mjCNSTR_CONTACT_FRICTIONLESS:mjCNSTR_CONTACT_ELLIPTIC))
                throw std::runtime_error("missing metal constraint");
            // Same total coaxial stiffness and damping ratio as the reduced
            // experiment. Share the thread stiffness across one circumference
            // (12 sectors). Further spatially distinct turns act in parallel.
            const bool flank=kind[i]==THREAD;
            const double scale=flank?12.:32.;
            const double K=1000.*(flank?80000.:150000.);
            const double C=2.*.35*std::sqrt(K*(flank?mt:mc));
            const double Rn=scale/(dt*(K*dt+C)), Rt=.001;
            d->efc_margin[j]=0.;
            for(int l=0;l<z.dim;l++){
                const double R=l?Rt:Rn;
                d->efc_R[j+l]=R;d->efc_D[j+l]=1./R;
                auto *kb=d->efc_KBIP+4*(j+l);
                kb[0]=l?0.:(z.dist>0.?1./(dt*dt):K*Rn/scale)/kb[2];
                kb[1]=1./dt;
                d->efc_diagApprox[j+l]=R*kb[2]/(1.-kb[2]);
            }
            z.mu=z.friction[0]*std::sqrt(Rt/Rn);
        }
    }
