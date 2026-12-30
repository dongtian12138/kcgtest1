// The observer runs after the completed physics step in a diagnostic
// process. No action, solver input, warm start or integrated pose is edited.
{
    static std::ofstream detail(scratch+"/detail.csv");
    static bool first=true;
    if(first){
        detail<<"row,time_s,digit,hand,ring,address,points_all,rows_all,iters,gap_um,normal_N,tangent_N,mu,pre_vn,post_vn,pre_vt,post_vt,face_x,face_y,face_z,x,y,z,friction_power_W,driven_motor_Nm\n"<<std::setprecision(17);
        first=false;
    }
    const int sample_idx=(k-first0)*refinement+l;
    std::vector<double> end_velocity(p.d->nefc);
    mj_mulJacVec(p.m,p.d,end_velocity.data(),p.d->qvel);
    if(p.m->opt.cone!=mjCONE_ELLIPTIC)throw std::runtime_error("expecting elliptic cone");
    for(int b=0;b<p.d->ncon;++b){
        const auto& cc=p.d->contact[b];
        int i=cc.geom[0],j=cc.geom[1];if(i<0||j<0||cc.efc_address<0||cc.dim!=3)continue;
        if((p.sys.tip.at(i)>=0)==(p.sys.tip.at(j)>=0))continue;
        int h=p.sys.tip.at(i)>=0?i:j;
        int other=h==i?j:i;
        if(p.m->geom_bodyid[other]!=p.sys.ring)continue;
        int ch=p.sys.tip.at(h);double w[6]{};
        mj_contactForce(p.m,p.d,b,w);
        const int addr=cc.efc_address;
        const double* v0=p.d->efc_vel+addr;const double* v1=end_velocity.data()+addr;
        const int sign=h==i?1:-1;
        int nsol=0;
        for(int is=0;is<mjNISLAND;is++)nsol=std::max(nsol,p.d->solver_niter[is]);
        detail<<sample_idx<<','<<p.d->time<<','<<(3-ch)<<','<<mj_id2name(p.m,mjOBJ_GEOM,h)
             <<','<<mj_id2name(p.m,mjOBJ_GEOM,other)<<','<<addr<<','<<p.d->ncon<<','<<p.d->nefc<<','<<nsol
             <<','<<1000.*cc.dist<<','<<.001*w[0]<<','<<.001*std::hypot(w[1],w[2])<<','<<cc.friction[0]
             <<','<<v0[0]<<','<<v1[0]<<','<<std::hypot(v0[1],v0[2])<<','<<std::hypot(v1[1],v1[2]);
        for(int a=0;a<3;++a)detail<<','<<sign*cc.frame[a];
        for(int a=0;a<3;++a)detail<<','<<cc.pos[a];
        detail<<','<<1.e-6*(v1[1]*w[1]+v1[2]*w[2])<<','<<1.e-6*p.d->actuator_force[ch+8]<<'\n';
    }
}
