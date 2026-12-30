    // Optional diagnostics, after integration and solver readout. No observation
    // here is shared with the plant, the drive command, or the trial evaluator.
    std::ofstream metal_log;
    std::vector<double> audit_velocity;
    void audit_metal(const char* directory){
        if(!metal_log.is_open()){
            metal_log.exceptions(std::ios::badbit|std::ios::failbit);
            metal_log.open(std::string(directory)+"/pressure.f64",std::ios::binary);
        }
        double rec[12]{d->time,0.,0.,0.,0.,0.,0.,0.,0.,0.,0.,0.};
        const double dt=m->opt.timestep;
        if(inside.end<elastic_start){
            audit_velocity.resize(d->nefc);
            mj_mulJacVec(m,d,audit_velocity.data(),d->qvel);
            rec[7]=last_iterations;rec[8]=last_miss_N;
            for(int i=inside.end;i<elastic_start;i++){
                const auto& z=d->contact[i];auto j=z.efc_address;
                if(j<0||(kind[i]!=THREAD&&kind[i]!=STOP))throw std::runtime_error("unaccounted metal contact");
                const auto* vel=audit_velocity.data()+j;
                const auto* lambda=d->efc_force+j;
                const bool flank=kind[i]==THREAD;
                const double K=flank?8.e7:1.5e8;
                const double C=.70*std::sqrt(K*m->body_mass[m->geom_bodyid[flank?ring_id:plug_id]]);
                const double g=z.dist+vel[0]*dt;
                const double fn=lambda[0]*.001;
                const double ideal=max(0.,-K*g-C*(vel[0]+max(0.,z.dist)/dt))*.001/(flank?12.:32.);
                rec[1]+=fn;rec[2]+=std::abs(fn-ideal);
                if(g>0.&&fn>1.e-8){rec[3]+=fn;rec[4]=max(rec[4],g);}
                if(z.dim==3){
                    const double excess=std::hypot(lambda[1],lambda[2])*.001-z.friction[0]*fn;
                    rec[5]=max(rec[5],excess);
                    const double w=(lambda[1]*vel[1]+lambda[2]*vel[2])*dt*1.e-6;
                    rec[6]+=w;rec[9]+=max(0.,w);
                }
                rec[10]=min(rec[10],fn);
                rec[11]+=z.dist>0.?fn:0.;
            }
        }
        metal_log.write(reinterpret_cast<const char*>(rec),sizeof(rec));
    }
