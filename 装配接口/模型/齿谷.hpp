// Additional row for an ideal valley of two triangular face gears.
// Same scalar joint, no new inertia or actuator. Fixed tendon J = d(spin)/dq.
// Around one valley the required torque is monotone in the step Delta:
//   T_left^- -> T_current^- / T_current^+ -> T_right^+
// with breakpoints at Delta=0 (existing dry friction) and Delta=-gap.
// The new row solves the second breakpoint at the end of this step.
// A constant offset cancels the saturated row identically on the old side.
struct Valley {
    int row=-1,link=-1;
    double gap=0.,half_jump=0.,bias=0.,old_force=0.;
    void begin(const mjModel*m,mjData*d,double u,double load,double mu_band){
        using namespace article;
        row=-1;link=-1;bias=half_jump=0.;
        if(load<=0.)return;
        link=mj_name2id(m,mjOBJ_TENDON,"j599_face_phase");
        if(link<0||m->tendon_frictionloss[link]!=0.)throw std::runtime_error("missing valley coordinate");
        const double scale=cam_height/(base_per_radian*cam_radius);
        const double left=-scale/(1.-ramp),right=scale/ramp;
        auto moment=[&](double slope,double sign){
            const double mu=sign*clutch_mu;
            return load*cam_radius*(slope+mu)/(1.-mu*slope);
        };
        const double range=moment(right,1.)-moment(left,-1.);
        // All torque units up to this line are N mm. MuJoCo uses kg mm^2/s^2.
        half_jump=1000.*(.5*range-mu_band);
        if(!(half_jump>0.))throw std::runtime_error("invalid force jump");
        gap=(u<ramp?u:u-1.)*base_per_radian;
        bias=u<ramp?half_jump:-half_jump;
        old_force=d->qfrc_applied[m->nv-1];
        d->qfrc_applied[m->nv-1]=old_force+bias;
        m->tendon_frictionloss[link]=half_jump;
    }
    void tune(mjModel*m,mjData*d){
        if(link<0)return;
        m->tendon_frictionloss[link]=0.;
        for(int j=0;j<d->nefc;j++){
            if(d->efc_type[j]==mjCNSTR_FRICTION_TENDON&&d->efc_id[j]==link){row=j;break;}
        }
        if(row<0)throw std::runtime_error("missing valley reaction");
        const double dt=m->opt.timestep;
        auto *kb=d->efc_KBIP+4*row;
        const double R=1.e-5;
        d->efc_pos[row]=gap;d->efc_margin[row]=0.;
        d->efc_R[row]=R;d->efc_D[row]=1./R;
        d->efc_diagApprox[row]=R*kb[2]/(1.-kb[2]);
        kb[0]=1./(dt*dt*kb[2]);kb[1]=1./dt;
    }
    void restore(const mjModel*m,mjData*d)const{
        if(link>=0)d->qfrc_applied[m->nv-1]=old_force;
    }
    double moment(const mjData*d)const{return row<0?0.:.001*(bias+d->efc_force[row]);}
};
