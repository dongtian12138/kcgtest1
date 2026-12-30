// Observation inside Plant::balanced_step, after the final constraint
// update, before integration. The last DOF is the positive tightening
// spin of the captive coupling ring relative to the plug.
// Project the real constraint Jacobian. Do not use a moment translated
// from a different axis or add the socket and wrist as a wrench pair.
if (j35_observe_spin) {
    const int k=m->nv-1;
    if(m->nq!=30||k!=28||m->jnt_dofadr[m->njnt-1]!=k||m->jnt_type[m->njnt-1]!=mjJNT_HINGE)
        throw std::runtime_error("spin coordinate");
    std::vector<mjtNum> input(m->nv,0.),unit(d->nefc),inertial(m->nv);
    input[k]=1.;
    mj_mulJacVec(m,d,unit.data(),input.data());
    mj_mulM(m,d,inertial.data(),d->qacc);
    // Sign follows the spin joint, unit kg mm^2/s^2 -> N m.
    double projection=0.,part[7]{};
    for(int i=0;i<d->nefc;i++){
        const double value=unit[i]*d->efc_force[i]*1.e-6;
        projection+=value;
        int g=6;
        if(d->efc_type[i]>=mjCNSTR_CONTACT_FRICTIONLESS){
            int c=d->efc_id[i];
            if(c<0||c>=d->ncon)throw std::runtime_error("contact row");
            if(c<first){
                const auto& con=d->contact[c];
                int a=con.geom[0],b=con.geom[1];
                if((sys.tip.at(a)>=0||sys.tip.at(b)>=0)&&
                  (m->geom_bodyid[a]==sys.ring||m->geom_bodyid[b]==sys.ring))g=0;
            }else if(kind[c]==THREAD)g=1;
            else if(kind[c]==THRUST)g=2;
            else if(kind[c]==PAWL)g=3;
            else if(kind[c]==STOP)g=5;
        }else if(i==inside.loss)g=4;
#ifdef J35_OBSERVE_VALLEY
        else if(i==inside.valley.row)g=4;
#endif
        part[g]+=value;
    }
    double bias=0.;
#ifdef J35_OBSERVE_VALLEY
    if(inside.valley.row>=0)bias=inside.valley.bias*1.e-6;
    if(std::abs(part[4]+bias-.001*inside.face_sliding_moment(d))>1.e-9)
        throw std::runtime_error("spin friction bookkeeping");
#endif
    // Cancel the artificial bias against its friction row in the
    // same units. Both belong to the single direction-sensitive face.
    const double row[]={d->time,d->qpos[29],d->qvel[k],
       part[0],part[1],part[2],part[3],part[4]+bias,part[5],part[6],
       d->qfrc_smooth[k]*1.e-6-bias,inertial[k]*1.e-6,
       projection-d->qfrc_constraint[k]*1.e-6,bias,
       (d->qfrc_smooth[k]+d->qfrc_constraint[k]-inertial[k])*1.e-6};
    j35_observe_spin->write(reinterpret_cast<const char*>(row),sizeof(row));
}
