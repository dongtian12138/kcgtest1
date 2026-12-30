// The actor commands have already been applied and the phase advanced.
// This observer neither creates contacts nor changes the simulated state.
{
    static std::ofstream highest(scratch+"/contacts.csv");
    static double high[3]{-1.,-1.,-1.};
    static bool fresh=true;
    if(fresh){
        highest.precision(17);
        highest<<"tick,sub,time_s,finger,F_N,hand,connector,normal_N,tangential_N,gap_um,prior_velocity_mm_s,x_mm,y_mm,z_mm,nx,ny,nz,lever_moment_z_Nmm,body,fx_N,fy_N,fz_N,couple_z_Nmm,axis_torque_Nmm";
        for(int g=0;g<p.m->nq;++g)highest<<",q"<<g;
        highest<<"\n";
        fresh=false;
    }
    double f[3][3]{};
    auto match=[&](int index,int& sign){
        const auto& c=p.d->contact[index];
        if(c.geom[0]<0||c.geom[1]<0)return -1;
        const int a=p.sys.tip.at(c.geom[0]),b=p.sys.tip.at(c.geom[1]);
        if((a>=0)==(b>=0))return -1;
        sign=a>=0?1:-1;
        const int body=p.m->geom_bodyid[c.geom[a>=0?1:0]];
        if(body!=p.sys.tool&&body!=p.sys.ring)return -1;
        return a>=0?a:b;
    };
    for(int i=0;i<p.d->ncon;i++){
        int sign=0;const int who=match(i,sign);if(who<0)continue;
        double w[6]{},r[3];mj_contactForce(p.m,p.d,i,w);if(w[0]<=0.)continue;
        mju_mulMatTVec3(r,p.d->contact[i].frame,w);
        for(int a=0;a<3;++a)f[who][a]+=(sign>0?.001:-.001)*r[a];
    }
    for(int j=0;j<3;j++){
        double value=mju_norm3(f[j]);
        if(value<=high[j] || value<=0.)continue;
        high[j]=value;
        for(int i=0;i<p.d->ncon;i++){
            int sign=0;const int who=match(i,sign);if(who!=j)continue;
            double w[6]{},r[3],a[3],tau[3];mj_contactForce(p.m,p.d,i,w);if(w[0]<=0.)continue;
            const auto& c=p.d->contact[i];
            mju_mulMatTVec3(r,c.frame,w);mju_sub3(a,c.pos,p.d->xpos+3*p.sys.ring);
            mju_cross(tau,a,r);
            const auto* R=p.d->xmat+9*p.sys.ring;
            const double moment=.001*sign*(R[2]*tau[0]+R[5]*tau[1]+R[8]*tau[2]);
            highest<<k<<','<<l<<','<<p.d->time<<','<<3-j<<','<<value
             <<','<<mj_id2name(p.m,mjOBJ_GEOM,c.geom[sign>0?0:1])
             <<','<<mj_id2name(p.m,mjOBJ_GEOM,c.geom[sign>0?1:0])
             <<','<<.001*w[0]<<','<<.001*std::hypot(w[1],w[2])
             <<','<<c.dist*1000.<<','<<p.d->efc_vel[c.efc_address];
            for(int h=0;h<3;h++)highest<<','<<c.pos[h];
            for(int h=0;h<3;h++)highest<<','<<sign*c.frame[h];
            const int target=p.m->geom_bodyid[c.geom[sign>0?1:0]];
            highest<<','<<moment<<','<<(target==p.sys.ring?"sleeve":"barrel");
            for(int h=0;h<3;h++)highest<<','<<.001*sign*r[h];
            double couple[3];mju_mulMatTVec3(couple,c.frame,w+3);
            const double pure=.001*sign*(R[2]*couple[0]+R[5]*couple[1]+R[8]*couple[2]);
            highest<<','<<pure<<','<<moment+pure;
            for(int g=0;g<p.m->nq;g++)highest<<','<<prior_pose[g];
            highest<<'\n';
        }
    }
}
