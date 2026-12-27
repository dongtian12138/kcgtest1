// Post-freeze impact verification through the reusable ring contact interface.
#include "ring_contact.hpp"
using namespace gauge;
extern "C" int impact_clock(mjModel*m,mjData*d,const char*asset,int cases,int solvers,
                    const double*poses,const double*plan,double*out,char*error){
 try{
  j599::RingContact device(asset); auto& mesh=device.surface;
  if(m->nq!=1||m->nv!=1||m->ngeom!=2)throw std::runtime_error("fixture data");
  for(int i=0;i<cases;i++){
    auto q=poses+i*5;
    Pose ring{angles(q[0]*rad,q[1]*rad,q[2]*rad),{q[3],q[4],0.}};
    auto at=[&](double depth){ring.p[2]=-depth;mesh.scan(j599::frame(ring.inverse()));};
    double left=5.8,right=left;
    for(int j=0;j<250;j++){
      right=left+.02;at(right);
      if(mesh.cross.active>0)break;
      left=right;
    }
    if(!mesh.cross.active)throw std::runtime_error("no contact in axial sweep");
    for(int j=0;j<24;j++){
       double a=.5*(left+right);at(a);
       if(mesh.cross.active)right=a;else left=a;
    }
    // Free slider released a measured distance from first contact.

    for(int l=0;l<solvers;l++){
        auto v=plan+l*6;const int hz=int(v[0]),steps=hz/128;
        device.clock={v[2],int(v[3]),mesh.skin,v[4]};
        const double start_now=left-v[5];
        m->opt.timestep=1./hz;
        mj_resetData(m,d);d->qpos[0]=-start_now;d->qvel[0]=-v[1];
        double gap=1e9,peak=0.,unload=0.,impulse=0.;
        int crossed=0,no_contact=0,invalid=0,touch=0,n=0;
        double work=0.,peakax=0.,at_peak=0.,preload=0.;
        double first=-1.,first_axial=-1.;
        for(int j=0;j<steps&&!invalid;j++)while(d->time+1.e-14<(j+1.)/hz){
            ring.p[2]=d->qpos[0];device.scan(ring.inverse());
            gap=std::min(gap,mesh.min_d);
            double before=d->qvel[0],pos=d->qpos[0];
            double rem=(j+1.)/hz-d->time;
            double dt=device.time_step(rem,ring,{0.,0.,before},{0.,0.,0.},std::abs(m->opt.gravity[2]));
            m->opt.timestep=dt;
            if(mesh.min_d< -mesh.penetration||mesh.cross.orphan){invalid=1;break;}
            mj_step1(m,d);
            if(d->ncon)throw std::runtime_error("fixture ghosts");
            device.add(m,d,0,1,ring);
            if(mesh.cross.active)++crossed;
            device.step2(m,d);++n;
            double sum=0.,fn=0.;
            for(int k=0;k<d->ncon;k++){
              double w[6]{};mj_contactForce(m,d,k,w);
              for(int j=0;j<3;j++)sum+=.001*d->contact[k].frame[3*j+2]*w[j];
              fn+=.001*w[0];
            }
            if(mesh.cross.active) {bool resolved=false;for(int k=0;k<d->ncon;k++)if(d->contact[k].dist<=0.&&d->contact[k].efc_address>=0)resolved=true; if(!resolved&&d->ncon>0)++no_contact;}
            if(fn>0){
                touch++;
                if(first<0){first=d->time-dt;first_axial=pos+left;}
                if(pos+left>1.e-7)preload+=sum*dt;
                if(sum>peakax){peakax=sum;at_peak=d->time-dt;}
            }
            work+=.5e-3*(before+d->qvel[0])*sum*dt;
            peak=std::max(peak,fn);impulse+=sum*dt;unload=std::max(unload,d->qvel[0]);
            for(int k=0;k<mjNWARNING;k++)if(d->warning[k].number)throw std::runtime_error("solver warning");
        }
        double momentum=.001*m->body_mass[1]*(d->qvel[0]+v[1]-m->opt.gravity[2]*d->time);
        double row[]={double(i),q[2],q[3],left,double(hz),v[1],v[2]*1000.,double(n),double(invalid),double(no_contact),
                      double(touch),double(crossed),std::max(0.,-1000.*gap),peak,impulse*1000.,momentum*1000.,
                      std::abs(impulse-momentum)*1000.,unload,d->qvel[0],-d->qpos[0],v[3],v[4],v[5],work*1.e6,
                      peakax,at_peak*1.e6,first*1.e6,first_axial*1000.,preload*1000.,d->time};
        std::copy_n(row,30,out+(i*solvers+l)*30);
    }
  }
  return 0;
 }catch(std::exception&e){std::snprintf(error,512,"%s",e.what());return -1;}
}
