// Static load or short torque impulse on an isolated captive-ring gauge.
// The only moving body has two independent DOFs. No kinematic pitch relation.
#include "ring_contact.hpp"
using namespace j599;
using namespace gauge;
extern "C" int passive(mjModel* m,mjData* d,const char* file,int cases,int steps,const double* plan,double* out,char* error){
 try{
    if(m->nq!=2||m->nv!=2||m->ngeom!=2)throw std::runtime_error("requires ring fixture");
    RingContact tool(file);
    for(int i=0;i<cases;i++){
        auto q=plan+10*i;
        mj_resetData(m,d);
        d->qpos[0]=q[0];d->qpos[1]=q[1];
        d->qvel[0]=q[2];d->qvel[1]=q[3];
        tool.mu=q[4];tool.clock.n=int(q[5]);
        double hz=q[6],load=q[7],torque=q[8],duration=q[9];
        double work=0.,loss=0.,depth=0.,peak=0.,momentumError=0.,angularError=0.;
        double firstD=d->qpos[0],firsttheta=d->qpos[1];int ns=0,misses=0,intersections=0;
        for(int j=0;j<steps;j++){
            while(d->time+1e-14<(j+1.)/hz){
                Pose ring{angles(180.*rad,0.,d->qpos[1]),{0.,0.,-d->qpos[0]}};
                tool.scan(ring.inverse());
                const double nowT=d->time<duration?torque:0.;
                d->qfrc_applied[0]=1000.*load;d->qfrc_applied[1]=1000.*nowT;
                const double vel=std::abs(d->qvel[0])+21.2*std::abs(d->qvel[1]);
                double rem=(j+1.)/hz-d->time;
                const double ax=9810.+std::abs(1000.*load)/m->body_mass[1]+std::abs(1000.*nowT)*21.2/m->body_inertia[3];
                const double dt=tool.time_step(rem,ring,{0.,0.,-d->qvel[0]},{0.,0.,-d->qvel[1]},ax+21.2*d->qvel[1]*d->qvel[1]);
                m->opt.timestep=dt;
                double u=d->qvel[0],w=d->qvel[1];
                mj_step1(m,d);
                int n=tool.add(m,d,0,1,ring);
                tool.step2(m,d);ns++;
                double fn=0.,fz=0.,mz=0.;
                for(int k=0;k<n;k++){
                    double sum[6]{},f[3]{};
                    mj_contactForce(m,d,k,sum);auto& c=d->contact[k];
                    mju_mulMatTVec3(f,c.frame,sum);
                    fn+=sum[0]*.001;
                    fz-=f[2]*.001;
                    mz-=(c.pos[0]*f[1]-c.pos[1]*f[0])*.001;
                }
                if(tool.surface.cross.active){
                    ++intersections;
                    if(!n||tool.surface.min_d>0.)++misses;
                }
                double tv[2]{0.,1.},axv[2];
                mj_mulM(m,d,axv,tv);
                double e=std::abs(.001*m->body_mass[1]*(d->qvel[0]-u)-(load+fz-.001*m->body_mass[1]*m->opt.gravity[2])*dt);
                double a=std::abs(.001*axv[1]*(d->qvel[1]-w)-(nowT+mz)*dt);
                momentumError=std::max(momentumError,e);
                angularError=std::max(angularError,a);
                work+=dt*.5*(load*(u+d->qvel[0])+nowT*(w+d->qvel[1]));
                loss-=dt*.5*(fz*(u+d->qvel[0])+mz*(w+d->qvel[1]));
                depth=std::max(depth,-1000.*tool.surface.min_d);
                peak=std::max(peak,fn);
            }
            double line[]={double(i),d->time,d->qpos[0],d->qpos[1],d->qvel[0],d->qvel[1],
                d->qpos[0]-firstD,d->qpos[1]-firsttheta,work,loss,depth,peak,momentumError,angularError,
                double(ns),double(misses),double(intersections)};
            std::copy_n(line,17,out+17*(steps*i+j));
        }
    }
    return 0;
 }catch(std::exception& e){std::snprintf(error,512,"%s",e.what());return -1;}
}
