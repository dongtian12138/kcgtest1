// Bench only. Use 8 or 3 active coordinates and the model-specific contact functions.
// No controller, axial feed, tooth tracking rule or reference sleeve angle.
#include "plant.hpp"
#include <memory>
#include <cstdio>
namespace mating {
struct Bench {
    mjModel*m; mjData*d;
    struct {double dt;} sys;
    // Declaration block, force construction, solver, thread and stop from the run.
#include "production.inc"
    Bench(mjModel*model,mjData*data,const char*name):m(model),d(data){
        if(!((m->nq==3&&m->nv==3)||(m->nq==9&&m->nv==8))||m->nu)throw std::runtime_error("bench coordinates");
        sys.dt=m->opt.timestep;
        mesh.init(name);mesh.timed=true;
        shell_id=mj_name2id(m,mjOBJ_GEOM,"wall0");
        plug_id=mj_name2id(m,mjOBJ_GEOM,"pilot");
        ring_id=mj_name2id(m,mjOBJ_GEOM,"nut_bound");
        if(std::min({shell_id,plug_id,ring_id})<0)throw std::runtime_error("missing bodies");
        insert=(1<<int(bearing::COUNT))-1;
        sock=Pose{R3{1.,0.,0.,0.,1.,0.,0.,0.,1.},V3{}};
        socket_inv=sock.inverse();
    }
    void advance(double*o,double target,double k,double damp,const double*external=nullptr){
        const int nq=m->nq,nv=m->nv;
        const bool axial=nq==3;
        auto core_yaw=[&](){
            if(axial)return 0.;
            double R[9];mju_quat2Mat(R,d->qpos+3);
            return std::atan2(-R[1],R[0]);
        };
        auto heading=[&](){return d->qpos[nq-1]-core_yaw();};
        auto speed=[&](){return d->qvel[nv-1]-(axial?0.:d->qvel[5]);};
        double tau=k*(target-heading())-damp*speed()+(external?.001*external[2]:0.);
        if(const char*bound=std::getenv("BENCH_MAX_CLOSING_NM")){
            const double cap=std::stod(bound);
            if(!(cap>0.))throw std::runtime_error("invalid torque limiter");
            tau=std::min(tau,cap);
        }
        // A pure external couple on the ring about its real axis. The free
        // joint uses body angular velocities. Positive spin is around -core Z.
        d->qfrc_applied[nv-1]=tau*1000000.;
        if(!axial)d->qfrc_applied[5]=-tau*1000000.;
        if(external){
            // Axial load at the sleeve joint origin. The screw motion is
            // entirely determined by constraints, not by the fixture input.
            const double F=external[1],dash=external[6];
            double a[3]={0.,0.,1.};
            if(!axial){double R[9];mju_quat2Mat(R,d->qpos+3);a[0]=R[2];a[1]=R[5];a[2]=R[8];}
            const double vbody=axial?d->qvel[0]:mju_dot3(a,d->qvel);
            const double f=F-dash*(d->qvel[nv-2]-vbody);
            if(axial)d->qfrc_applied[0]=-1000.*(external[0]+f);
            else for(int i=0;i<3;i++)d->qfrc_applied[i]=-1000.*(external[0]+f)*a[i];
            d->qfrc_applied[nv-2]=1000.*f;
            // external[2] is measured in N mm. No controller state is consulted.
        }
        mj_step1(m,d);
        body=Pose::body(d,m->geom_bodyid[plug_id]);
        ring=Pose::body(d,m->geom_bodyid[ring_id]);
        first=d->ncon;
        for(int i=0;i<first;i++){
            const auto&g=d->contact[i].geom;
            if(m->geom_bodyid[g[0]]!=m->geom_bodyid[shell_id]&&m->geom_bodyid[g[1]]!=m->geom_bodyid[shell_id])
                throw std::runtime_error("unexpected fixture contact");
            kind[i]=GUIDE;
        }
        inside.add(m,d);
        for(int i=inside.start;i<inside.thrust;i++)kind[i]=int(PAWL);
        for(int i=inside.thrust;i<inside.end;i++)kind[i]=int(inside.cam(i)?PAWL:THRUST);
        contact();
        detail(socket_inv*body);
#ifdef J35_L_SOURCE
        solve(false);
#else
        solve();
#endif
        if(d->qfrc_applied[nv-1]!=tau*1.e6)throw std::runtime_error("unrestored torque");
        for(int i=0;i<mjNWARNING;i++)if(d->warning[i].number)throw std::runtime_error("MuJoCo warning");
        if(interface.outside_leaf || interface.outside_shield || interface.wrong_hole)
            throw std::runtime_error("insert profile range");
        double forces[GROUPS]{};
        for(int i=0;i<d->ncon;i++){
            double f[6]{};mj_contactForce(m,d,i,f);
            forces[kind[i]]+=.001*f[0];
        }
        if(external){
            double nsum=0.,maxcone=0.,through=0.,lift=0.,clearload=0.,pressure_work=0.;
            const double theta=d->qpos[nq-1],dt=m->opt.timestep;
            const double advance=theta-inside.roll;
            const double stroke=article::half-d->qpos[nq-2];
            o[61]=inside.phase;o[62]=coupling::Inside::rise(inside.roll);
            o[66]=inside.x;o[67]=inside.roll;
            o[68]=advance;
            // Each cylinder has two relative speeds, normal and circumferential.
            // Accumulate exact work from the current contact Jacobian and report
            // nonlinearity at the crest separately from the solver residual.
            for(int j=inside.thrust;j<inside.end;++j){
                const auto&g=d->contact[j];double F[6]{};mj_contactForce(m,d,j,F);
                const int l=g.efc_address,ic=j-inside.thrust;
                const double final_gap=inside.exact_gap(m,d,j);
                const double ref=.001*inside.predicted(m,d,j), measured=.001*F[0];
                const double*jn=d->efc_J+l*nv;
                const double expected=inside.slope_n[ic];
                o[69]=std::max(o[69],std::abs(jn[nv-2]-expected));
                o[69]=std::max(o[69],std::abs(jn[nv-1]-inside.slope_t[ic]));
                for(int x=0;x<nv-2;x++)o[69]=std::max(o[69],std::abs(jn[x]));
                const double G=inside.clearance[ic]+dt*mju_dot(jn,d->qvel,nv);
                if(inside.cam(j)&&inside.height>=0.){
                    o[70]=std::max(o[70],std::abs(G-final_gap));
                }
                through+=ref;nsum+=measured;
                if(final_gap>1e-7&&measured>1e-5)clearload+=measured;
                if(G>1e-7&&measured>1e-5)o[71]+=measured;
                maxcone=std::max(maxcone,.001*(std::hypot(F[1],F[2])-g.friction[0]*F[0]));
                lift+=std::abs(ref-measured);
                double power=0.,axial_force=0.;
                for(int z=0;z<g.dim;z++){
                    const double*jac=jn+z*nv;
                    double q=F[z]*mju_dot(jac,d->qvel,nv);
                    power+=q;axial_force+=F[z]*jac[nv-2];
                    if(z)o[72]+=q*dt*1.e-6;
                }
                o[inside.front(j)?63:64]+=.001*axial_force*(inside.front(j)?-1.:1.);
                if(inside.cam(j)){
                    o[65]+=.001*axial_force;
                    o[45]+=1.e-6*F[0]*jn[nv-1];
                }
                pressure_work+=power*dt*1.e-6;
                const double cold=inside.old_stretch[ic],warm=d->userdata[ic];
                const double g0=std::min(0.,inside.clearance[ic]),g1=std::min(0.,final_gap);
                const double du=.5e-6*(inside.normal_K[ic]*(g1*g1-g0*g0)+inside.tangent_K[ic]*(warm*warm-cold*cold));
                o[73]+=du;
                o[74]+=.5e-6*(inside.normal_K[ic]*g1*g1+inside.tangent_K[ic]*warm*warm);
            }
            o[75]=pressure_work;
            o[76]=pressure_work+o[73];
            if(!axial){
                o[77]=d->qpos[0];o[78]=d->qpos[1];
                for(int j=0;j<4;j++)o[79+j]=d->qpos[3+j];
            }else o[79]=1.;
            o[83]=2.*article::half-stroke-coupling::Inside::rise(theta);
            o[40]=nsum;o[41]=through;o[42]=lift;o[43]=clearload;o[44]=maxcone;
            for(int i=0;i<d->ncon;++i){
                const auto&g=d->contact[i];const int at=g.efc_address;
                if(at<0)continue;
                for(int j=0;j<g.dim;++j){
                    const double* jac=d->efc_J+(at+j)*nv;const double lam=d->efc_force[at+j];
                    if(kind[i]==THREAD||kind[i]==OTHER)o[46]+=jac[nv-1]*lam*1e-6;
                    if(kind[i]==THRUST)o[47]+=jac[nv-1]*lam*1e-6;
                    if(kind[i]==PAWL)o[48]+=jac[nv-1]*lam*1e-6;
                    if(kind[i]==CLIP)o[49]+=jac[axial?0:2]*lam*.001;
                    if(kind[i]==SEAL)o[50]+=jac[axial?0:2]*lam*.001;
                    if(kind[i]==BAND)o[51]+=jac[axial?0:2]*lam*.001;
                    if(kind[i]==BORE)o[52]+=jac[axial?0:2]*lam*.001;
                }
            }
            o[53]=d->qfrc_constraint[nv-1]*1e-6;
            o[54]=d->qfrc_smooth[nv-1]*1e-6;
            o[55]=d->qvel[nv-1];o[56]=d->qvel[nv-2];o[57]=d->qvel[axial?0:2];
            o[58]=d->ncon;o[59]=d->nefc;
        }

        o[96]=tangential_work[0];o[97]=delta_energy[0];
        o[98]=tangential_work[1];o[99]=delta_energy[1];
        o[100]=peak_step_creation[0];o[101]=peak_step_creation[1];
        o[102]=cone_error;o[103]=projection_error;o[104]=contacts_shear;
        o[105]=shear_energy[0];o[106]=shear_energy[1];o[107]=open_force;
        o[0]=d->time;o[1]=-d->qpos[axial?0:2];o[2]=article::half-d->qpos[nq-2];o[3]=heading();
        o[4]=speed();o[5]=tau;o[6]=forces[THREAD];o[7]=forces[STOP];o[8]=pack.wet;
        o[9]=mesh.min_d;o[10]=nthread;o[11]=forces[PAWL];o[12]=forces[THRUST];
        o[13]=forces[SEAL];o[14]=forces[CLIP];o[15]=forces[BAND];
        o[16]=core_yaw();o[17]=axial?0.:std::hypot(d->qpos[0],d->qpos[1]);
        o[18]=axial?0.:2.*std::asin(std::hypot(d->qpos[4],d->qpos[5]));
        o[19]=forces[GUIDE]+forces[OTHER];o[20]=d->qpos[nq-1];
        if(external){
            o[21]=mesh.cross.active;o[22]=mesh.cross.filled;o[23]=nsheet;
            o[24]=mesh.cross.covered;o[25]=mesh.cross.projected;
            o[26]=d->qfrc_applied[nv-2]*.001;o[27]=forces[BORE];
#ifdef J35_RESOLVE_METAL
            o[28]=last_iterations;o[29]=last_miss_N;
            if(inside.end<elastic_start){
                std::vector<double> observed_velocity(d->nefc);
                mj_mulJacVec(m,d,observed_velocity.data(),d->qvel);
                std::vector<double> aJ(d->nefc);
                mj_mulJacVec(m,d,aJ.data(),d->qacc);
                for(int u=0;u<std::min(int(mjNISLAND),std::max(int(d->nisland),1));++u)
                    o[36]=std::max(o[36],double(d->solver_niter[u]));
                const double dt=sys.dt;
#ifdef J35_SHARED_SHELL
                const double shared=axial_resultant_N()/shell_rate;
#endif
                for(int i=inside.end;i<elastic_start;i++){
                    const auto& c=d->contact[i];
                    const int j=c.efc_address;const auto *v=observed_velocity.data()+j;
                    const auto *lambda=d->efc_force+j;
                    const bool thread=kind[i]==THREAD||kind[i]==OTHER;
                    if(j<0||(!thread&&kind[i]!=STOP))throw std::runtime_error("invalid witness");
#ifdef J35_SHARED_SHELL
                    const double L=thread?double(threaded::nqring):32.,K=thread?1000.*turn_rate:1.5e8;
                    const double offset=beta[i]*shared;
#else
                    const double L=thread?double(threaded::nqring):32.,K=1000.*(thread?article::k_thread:article::k_stop);
#endif
                    const double mass=m->body_mass[m->geom_bodyid[thread?ring_id:plug_id]];
                    const double C=2.*article::damping_ratio*std::sqrt(K*mass),gap=c.dist+dt*v[0];
#ifdef J35_SHARED_SHELL
                    const double expect=max(0.,-K*(gap+offset)-C*(v[0]+max(0.,c.dist)/dt))*.001/L;
#else
                    const double expect=max(0.,-K*gap-C*(v[0]+max(0.,c.dist)/dt))*.001/L;
#endif
                    const double f=lambda[0]*.001;
                    if(f< -1.e-8)throw std::runtime_error("negative pressure");
                    o[30]+=std::abs(f-expect);
                    const double vp=d->efc_vel[j]+dt*aJ[j];
                    const double gp=c.dist+dt*vp;
#ifdef J35_SHARED_SHELL
                    const double accp=max(0.,-K*(gp+offset)-C*(vp+max(0.,c.dist)/dt))*.001/L;
#else
                    const double accp=max(0.,-K*gp-C*(vp+max(0.,c.dist)/dt))*.001/L;
#endif
                    o[37]+=std::abs(f-accp);
                    o[38]+=std::abs(accp-expect);
                    o[39]=max(o[39],std::abs(vp-v[0]));
                    if(gap>0.&&f>1.e-8){o[31]+=f;o[32]=max(o[32],gap);}
                    if(c.dim==3){
                        const double norm=std::hypot(lambda[1],lambda[2])*.001;
                        o[33]=max(o[33],norm-f*c.friction[0]);
                        const double work=(lambda[1]*v[1]+lambda[2]*v[2])*1.e-6*dt;
                        o[34]+=work; o[35]+=max(0.,work);
                    }
                }
            }
#endif
        }
    }
};
}
extern "C" int operate(mjModel*m,mjData*d,const char*path,int n,const double*command,double*out,char*err){
    int i=0;
    try{
        auto t=std::make_unique<mating::Bench>(m,d,path);
        for(;i<n;i++,out+=21,command+=3)t->advance(out,command[0],command[1],command[2]);
    }catch(const std::exception&e){std::snprintf(err,256,"%s",e.what());}
    return i;
}
extern "C" int full_turn(mjModel*m,mjData*d,const char*path,int n,const double*command,double*out,char*err,unsigned char*memory){
    int i=0;
    try{
        auto t=std::make_unique<mating::Bench>(m,d,path);
        // The rubber loading path belongs to the fixture state, alongside mjData.
        // Retain all site histories even when logging or restarting in blocks.
        for(int j=0;j<128;j++)d->userdata[12+j]=memory[j]!=0;
        #ifdef J35_RESOLVE_METAL
        constexpr int stride=108;
#else
        constexpr int stride=28;
#endif
        for(;i<n;i++,out+=stride,command+=7){
            t->advance(out,command[4],.001*command[3],.001*command[5],command);
            out[60]=std::count(t->interface.reversed,t->interface.reversed+128,true);
            out[84]=t->interface.band_radial;out[85]=t->interface.band_elastic;
            out[86]=t->interface.band_offset;out[87]=t->interface.band_station;
            out[88]=t->interface.band_count;
            out[89]=d->qvel[m->nq==3?0:2];
            for(int k=0;k<d->ncon;k++){
                const auto& c=d->contact[k];const int l=c.efc_address;
                if(l<0)continue;
                if(t->kind[k]==mating::BAND || t->kind[k]==mating::CLIP){
                    const int pair=t->kind[k]==mating::CLIP?92:90;
                    double fj[6]{};mj_contactForce(m,d,k,fj);
                    const double nz=c.frame[2],nr=std::sqrt(std::max(1.e-12,1.-nz*nz));
                    const double ft=c.frame[5]*fj[1]+c.frame[8]*fj[2];
                    const double radial=nr*fj[0]-nz*ft/nr;
                    out[pair]+=.001*radial;
                    const double discrepancy=.001*std::abs(radial+nr*t->spring[k]*c.dist);
                    out[pair+1]+=discrepancy;
                }
                if(t->kind[k]==mating::SEAL){
                    double fj[6]{};mj_contactForce(m,d,k,fj);
                    out[c.pos[0]*c.pos[0]+c.pos[1]*c.pos[1]>16.*16.?94:95]+=fj[0]*c.frame[2]*.001;
                }
            }
            if(!std::getenv("BENCH_KEEP_FREE") && out[1]<=0. && out[1]-out[2]<=0.){++i;break;}
        }
        for(int j=0;j<128;j++)memory[j]=d->userdata[12+j]!=0.;
    }catch(const std::exception&e){std::snprintf(err,256,"%s",e.what());}
    return i;
}
// Bare plug with the metal body secured to the fixture. There is no
// receptacle, screw, external cam activation, wire or prescribed nut speed.
extern "C" int bare(mjModel*m,mjData*d,int n,const double*cmd,double*out,char*err){
    int i=0;
    try{
        if(m->nq!=2||m->nv!=2||m->nu||mj_name2id(m,mjOBJ_BODY,"socket")>=0)
            throw std::runtime_error("expected two-coordinate free nut");
        coupling::Inside rig;
        for(;i<n;i++,out+=20,cmd+=5){
            // Command channels Fz [N], arm angle, k [N m/rad], c [N m s/rad], torque [N m].
            const double spin=d->qpos[1],speed=d->qvel[1],dt=m->opt.timestep;
            const double tq=cmd[2]*(cmd[1]-spin)-cmd[3]*speed+cmd[4];
            d->qfrc_applied[1]=tq*1.e6;d->qfrc_applied[0]=cmd[0]*1.e3;
            mj_step1(m,d);rig.add(m,d);rig.solve(m,d);
            if(m->nuserdata!=1016||d->ncon!=12)throw std::runtime_error("unexpected exposed fixture contact");
            out[0]=d->time;out[1]=d->qpos[1];out[2]=d->qvel[1];out[3]=article::half-d->qpos[0];
            out[4]=d->qvel[0];out[5]=tq;out[6]=-d->qfrc_constraint[1]*1.e-6;
            out[7]=rig.phase;out[8]=coupling::Inside::rise(spin);
            for(int j=0;j<d->ncon;j++){
                auto &g=d->contact[j];const int r=g.efc_address;
                const double N=d->efc_force[r]*.001;
                const double t=g.dim==3?d->efc_force[r+2]*.001:0.;
                const double*jn=d->efc_J+2*r;
                const double G=rig.clearance[j]+dt*mju_dot(jn,d->qvel,2);
                const double actual=rig.exact_gap(m,d,j);
                out[9+(j/4)]+=N;
                out[12]=std::max(out[12],std::abs(N-.001*rig.predicted(m,d,j)));
                if(G>1.e-7&&N>1.e-5)out[13]+=N;
                out[14]=std::max(out[14],std::abs(t)-g.friction[0]*N);
                if(actual>1.e-7 && N>1.e-5)out[15]+=N;
                if(rig.cam(j)&&rig.height>=0.)out[16]=std::max(out[16],std::abs(G-actual));
                const double cold=rig.old_stretch[j],warm=d->userdata[j];
                const double g0=std::min(0.,rig.clearance[j]),g1=std::min(0.,actual);
                out[17]+=.5e-6*(rig.normal_K[j]*(g1*g1-g0*g0)+rig.tangent_K[j]*(warm*warm-cold*cold));
                out[18]+=1e-6*dt*d->efc_force[r]*mju_dot(jn,d->qvel,2);
                if(g.dim==3)out[18]+=1e-6*dt*d->efc_force[r+2]*mju_dot(jn+4,d->qvel,2);
            }
            out[19]=out[17]+out[18];
            for(int j=0;j<mjNWARNING;j++)if(d->warning[j].number)throw std::runtime_error("MuJoCo warning");
        }
    }catch(const std::exception&e){std::snprintf(err,256,"%s",e.what());}
    return i;
}
