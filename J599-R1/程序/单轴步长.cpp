#include "contact_clock.hpp"
// A one-DOF gravity impact fixture. Deliberately no servo or assembly
// controller. The body can rebound. The two geometries only select bodies.
#include <memory>
#include "frames.hpp"
#include "surface.hpp"
using namespace gauge;
using namespace threaded;
inline Xform as_frame(const Pose& a) {
 const auto&r=a.r;return {{r[0],r[3],r[6]},{r[1],r[4],r[7]},{r[2],r[5],r[8]},{a.p[0],a.p[1],a.p[2]}};
}
static void add(mjModel*m,mjData*d,V3 p,V3 n,double gap,double margin,double tc){
    mjContact c{};c.dist=gap;c.includemargin=margin;c.dim=3;c.efc_address=-1;
    c.geom1=c.geom[0]=0;c.geom2=c.geom[1]=1;
    c.flex[0]=c.flex[1]=c.elem[0]=c.elem[1]=c.vert[0]=c.vert[1]=-1;
    std::copy_n(p.data(),3,c.pos);std::copy_n(n.data(),3,c.frame);
    V3 axis=std::abs(n[2])<.85?V3{0.,0.,1.}:V3{1.,0.,0.};
    auto a=cross(axis,n);mju_normalize3(a.data());auto b=cross(n,a);
    std::copy_n(a.data(),3,c.frame+3);std::copy_n(b.data(),3,c.frame+6);
    c.friction[0]=c.friction[1]=.45;c.friction[2]=.01;c.friction[3]=c.friction[4]=.001;
    c.solimp[0]=.996;c.solimp[1]=.999;c.solimp[2]=.02;c.solimp[3]=.5;c.solimp[4]=2.;
    c.solref[0]=tc;c.solref[1]=1.;
    if(mj_addContact(m,d,&c))throw std::runtime_error("fixture capacity");
}
extern "C" int impact_clock(mjModel*m,mjData*d,const char*asset,int cases,int solvers,
                    const double*poses,const double*plan,double*out,char*error){
 try{
  Scene mesh;mesh.init(asset);mesh.skin=.025;
  if(m->nq!=1||m->nv!=1||m->ngeom!=2)throw std::runtime_error("fixture data");
  for(int i=0;i<cases;i++){
    auto q=poses+i*5;
    Pose ring{angles(q[0]*rad,q[1]*rad,q[2]*rad),{q[3],q[4],0.}};
    auto at=[&](double depth){ring.p[2]=-depth;mesh.scan(as_frame(ring.inverse()));};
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
        j599::ContactClock clock{v[2],int(v[3]),mesh.skin,v[4]};
        const double start_now=left-v[5];
        m->opt.timestep=1./hz;
        mj_resetData(m,d);d->qpos[0]=-start_now;d->qvel[0]=-v[1];
        double gap=1e9,peak=0.,unload=0.,impulse=0.;
        int crossed=0,no_contact=0,invalid=0,touch=0,n=0;
        double work=0.,peakax=0.,at_peak=0.,preload=0.;
        double first=-1.,first_axial=-1.;
        for(int j=0;j<steps&&!invalid;j++)while(d->time+1.e-14<(j+1.)/hz){
            at(-d->qpos[0]);
            gap=std::min(gap,mesh.min_d);
            double before=d->qvel[0],pos=d->qpos[0];
            double rem=(j+1.)/hz-d->time;
            double dt=clock.dt(rem,mesh.min_d,std::abs(before),std::abs(m->opt.gravity[2]));
            m->opt.timestep=dt;
            if(mesh.min_d< -mesh.penetration||mesh.cross.orphan){invalid=1;break;}
            mj_step1(m,d);
            if(d->ncon)throw std::runtime_error("fixture ghosts");
            for(auto& z:mesh.contacts)if(z.d<=clock.contact){
               add(m,d,ring.apply({z.p.x,z.p.y,z.p.z}),map3(ring.r,{z.n.x,z.n.y,z.n.z}),z.d,clock.contact,v[2]);
            }
            if(mesh.cross.active){
              ++crossed;
              if(!d->ncon||mesh.min_d>0.){std::fprintf(stderr,"gap=% .16g, contacts=%d depth=%g active=%d grazing=%d covered=%d speed=%.11f time=%.11f q=%.15f\n",mesh.min_d,d->ncon,mesh.cross.depth,int(mesh.cross.active),int(mesh.cross.grazing),int(mesh.cross.covered),d->qvel[0],d->time,d->qpos[0]);++no_contact;}
            }
            if(d->ncon){
               mj_makeConstraint(m,d);mj_island(m,d);mj_transmission(m,d);mj_projectConstraint(m,d);mj_fwdVelocity(m,d);
            }
            mj_step2(m,d);++n;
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
