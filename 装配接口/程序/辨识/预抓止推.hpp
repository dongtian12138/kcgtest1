// Read the converged contact rows before native integration. Use a copy
// for M^-1 residuals. Never write to d or the model during this audit.
const int z_dof=m->nv-2;
const double h=m->opt.timestep;
const double x0=d->qpos[m->nq-2],vz=d->qvel[z_dof];
const double p1=x0+h*(vz+h*d->qacc[z_dof]);
std::vector<double> full(m->nv),F(m->nv),dv(m->nv),jvel(d->nefc);
mj_mulM(m,d,full.data(),d->qacc);
for(int i=0;i<m->nv;i++)F[i]=d->qfrc_smooth[i]+d->qfrc_constraint[i]-full[i];
mj_solveM(m,d,dv.data(),F.data(),1);
mj_mulJacVec(m,d,jvel.data(),d->qacc);
const double pf=p1+h*h*dv[z_dof];
double n_sum=0.,local_error=0.,k_gap=0.,lift=0.,shear=0.;
for(int i=first;i<elastic_start;i++){
   const auto &c=d->contact[i];const int k=c.efc_address;
   const double sg=i-first<2?-1.:1.;
   const double gap=c.dist+h*(d->efc_vel[k]+h*jvel[k]);
   const double N=.001*d->efc_force[k];
   n_sum+=N;local_error+=std::abs(N-40000.*std::max(0.,-gap));
   k_gap=std::max(k_gap,std::abs(gap-(article::half-sg*p1)));
   if(gap>0.)lift+=N;
   if(c.dim==3)shear+=.001*std::hypot(d->efc_force[k+1],d->efc_force[k+2]);
}
auto normal=[](double p){return 80000.*std::max(0.,std::abs(p)-article::half);};
