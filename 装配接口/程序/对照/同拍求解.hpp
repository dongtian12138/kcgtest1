// Diagnostic integrator for the 11 B4 joint PD actuators only.
// Solve the end-of-step affine motor law and the original contact constraints
// at the same acceleration. M+h*D+h*h*K is a tangent, not extra inertia.
void servo_step2(){
    constexpr int count=11;
    const double h=m->opt.timestep;
    if(m->nu!=count || m->na!=0 || m->nv!=23 || m->opt.solver!=mjSOL_NEWTON)
        throw std::runtime_error("unit joint drive B4 is required");
    for(int k=0;k<m->nv;k++)if(m->dof_damping[k]!=0.)
        throw std::runtime_error("separate passive damping is not represented");
    mj_fwdActuation(m,d);
    int dof[count],md[count],set[count];
    double mass[count],force[count],slope[count],low[count],high[count];
    for(int j=0;j<count;j++){
        int i=m->jnt_dofadr[m->actuator_trnid[j*2]];
        dof[j]=i;
        int k=md[j]=m->M_rowadr[i]+m->M_rownnz[i]-1;
        if(m->M_colind[k]!=i || m->actuator_gear[j*6]!=1. || m->actuator_trntype[j]!=mjTRN_JOINT ||
            m->actuator_biastype[j]!=mjBIAS_AFFINE || m->actuator_gaintype[j]!=mjGAIN_FIXED ||
            m->actuator_ctrllimited[j] || !m->actuator_forcelimited[j])
            throw std::runtime_error("unsupported nonaffine drive");
        mass[j]=d->M[k];
        low[j]=m->actuator_forcerange[2*j];high[j]=m->actuator_forcerange[2*j+1];
        const auto* b=m->actuator_biasprm+j*mjNBIAS;
        const double kp=-b[1],kd=-b[2];
        const double f=m->actuator_gainprm[mjNGAIN*j]*d->ctrl[j]+b[0]-kp*d->actuator_length[j]-kd*d->actuator_velocity[j];
        if(std::abs(d->qfrc_actuator[i]-std::clamp(f,low[j],high[j]))>1.e-4)
            throw std::runtime_error("force decomposition does not match this drive");
        force[j]=f-h*kp*d->qvel[i];
        slope[j]=h*(kd+h*kp);
        set[j]=(force[j]>high[j])-(force[j]<low[j]);
    }
    bool done=false;
    for(int attempt=0;attempt<12;attempt++){
        for(int j=0;j<count;j++){
            d->M[md[j]]=mass[j]+(set[j]?0.:slope[j]);
            d->qfrc_actuator[dof[j]]=set[j]>0?high[j]:set[j]<0?low[j]:force[j];
        }
        mj_factorM(m,d);
        mj_island(m,d);mj_projectConstraint(m,d);
        mj_fwdAcceleration(m,d);mj_fwdConstraint(m,d);
        done=true;
        for(int j=0;j<count;j++){
            const double end=force[j]-slope[j]*d->qacc[dof[j]];
            double expected=std::clamp(end,low[j],high[j]);
            const double used=set[j]?d->qfrc_actuator[dof[j]]:end;
            if(std::abs(used-expected)>1.e-5){
                set[j]=(end>high[j])-(end<low[j]);done=false;
            }
            d->qfrc_actuator[dof[j]]=d->actuator_force[j]=expected;
        }
        if(done)break;
    }
    if(!done)throw std::runtime_error("drive saturation iteration did not converge");
    for(int j=0;j<count;j++)d->M[md[j]]=mass[j];
    mj_factorM(m,d);
    // Restore the physical inertia before reading the accelerometer/wrist
    // or advancing q. Euler here only applies the already coupled velocity.
    mj_sensorAcc(m,d);mj_checkAcc(m,d);mj_Euler(m,d);
}
