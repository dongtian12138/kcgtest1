// REJECTED comparison only. Hard-seat clamp is strongly time-step dependent.
// J599 R2 coaxial rig: four independent DOFs. No joint equality or prescribed lead.
// Public units are N, mm, N mm, rad, s. The MuJoCo model uses kg and mm.
#include "ring_contact.hpp"
#include <cmath>
#include <cstdio>
#include <algorithm>
#include <stdexcept>
#include <vector>
#include <string>
using namespace j599;
namespace {
constexpr double pi=3.14159265358979323846;
struct Curve {
    const double* t;
    int rows,cols;
    double eval(double x, int col, bool leftZero=true)const{
        if(x<=t[0])return leftZero?0:t[col];
        if(x>=t[(rows-1)*cols])return t[(rows-1)*cols+col];
        int a=0,b=rows-1;
        while(b-a>1){int j=(a+b)/2;if(x>=t[j*cols])a=j;else b=j;}
        const double* p=t+a*cols;
        return p[col]+(p[cols+col]-p[col])*(x-p[0])/(p[cols]-p[0]);
    }
};
enum class Zone { thread=0, shoulder=1, front=2, back=3, face=4 };
struct Press {
    const mjModel* m;mjData *d;
    double tau;
    double gap[5]={1e6,1e6,1e6,1e6,1e6};
    int z[6]{};
    void add(Zone zone,int first,int second,double g,double R,double axial,double nz,double nt,double nr,double mu,double time=0){
        // Three equivalent resultants for balanced coaxial loads. The contact
        // rows contain full local normal/tangent Jacobians including shell friction.
        auto slot=int(zone);gap[slot]=std::min(gap[slot],g);
        if(g>1e-7)return;
        if(std::abs(nz*nz+nt*nt+nr*nr-1)>1e-7)throw std::runtime_error("bad normal");
        for(int j=0;j<3;j++){
            double a=2*pi*j/3.,c=std::cos(a),s=std::sin(a);
            mjContact h{};h.dist=g;h.includemargin=1e-7;h.dim=mu>0?3:1;h.efc_address=-1;
            h.geom1=h.geom[0]=first;h.geom2=h.geom[1]=second;
            h.flex[0]=h.flex[1]=h.elem[0]=h.elem[1]=h.vert[0]=h.vert[1]=-1;
            h.pos[0]=R*c;h.pos[1]=R*s;h.pos[2]=axial;
            h.frame[0]=nr*c-nt*s;h.frame[1]=nr*s+nt*c;h.frame[2]=nz;
            double axis[3]={c,s,0};
            mju_cross(h.frame+3,h.frame,axis);mju_normalize3(h.frame+3);
            mju_cross(h.frame+6,h.frame,h.frame+3);
            h.friction[0]=h.friction[1]=mu;h.friction[2]=.01;h.friction[3]=h.friction[4]=.001;
            h.solimp[0]=.9975;h.solimp[1]=.99975;h.solimp[2]=.007;h.solimp[3]=.5;h.solimp[4]=2.;
            h.solref[0]=time>0?time:tau;h.solref[1]=1.;
            if(mj_addContact(m,d,&h))throw std::runtime_error("contact buffer");
        }
    }
    void screw(double D,double psi,double pitch,double helix,double R,double mu,const double* planes,int n,int k0,int k1){
        // Separating planes of the 3-D thread solids projected exactly into
        // (helix * angle, relative penetration) after eliminating common radius.
        // Only the active surface contributes. Finite entry and exit cuts are retained.
        double x=std::fmod(helix*psi,pitch);if(x<0)x+=pitch;
        for(int k=k0;k<=k1;k++){
            const double u=x+k*pitch;
            int id=-1;double dist=-1e30,unit=0,radial=0.;
            for(int j=0;j<n;j++){
                auto p=planes+3*j;
                const double g=p[0]*u+p[1]*D+p[2];
                // Use the identical active facets as the independent gauge. The
                // radial part of a 60 degree flank is |nz|/sqrt(3).
                if(g>dist){id=j;dist=g;}
            }
            auto p=planes+3*id;
            if(std::abs(std::abs(p[0])-.7071067811865475)<1e-7)radial=std::abs(p[1])/std::sqrt(3.);
            const double a=-p[0]*helix/R,b=-p[1];unit=std::sqrt(a*a+b*b+radial*radial);
            if(!(unit>1e-12))throw std::runtime_error("degenerate thread plane");
            add(Zone::thread,0,2,dist/unit,R,-.5*std::max(0.,D-6.3754),b/unit,a/unit,radial/unit,mu);
        }
    }
};
}
extern "C" int run_rig(mjModel*m,mjData*d,const double*p,const double*planes,int np,int k0,int k1,const int* nt,
    const double*spring,const double*ringseal,const double*cells,const double*emi,
    const double*inputs,int rows,int substeps,double*out,char*err,const char*meshpath){
 try{
    if(m->nq!=4||m->nv!=4||m->ngeom!=4||rows<1||substeps<1)throw std::runtime_error("rig size");
    const Curve springF{spring,nt[0],nt[1]},ringF{ringseal,nt[2],nt[3]},cellF{cells,nt[4],nt[5]},emiF{emi,nt[6],nt[7]};
    const double pitch=p[0],helix=p[1],mid=p[2],stop=p[3],play=p[4],Rface=p[5],T=p[6],height=p[7],broad=p[8],prefix=p[9],
      muT=p[10],muB=p[11],muF=p[12],muE=p[13],G=p[14],Gcell=p[15],tau=p[16],gearTau=p[17],seatR=p[18],phase=p[19];
    const int count=int(p[20]);const bool history=p[21]!=0.;
    std::unique_ptr<RingContact> triangles;
    if(meshpath&&*meshpath){triangles=std::make_unique<RingContact>(meshpath);triangles->mu=muT;triangles->clock.tau=tau;}
    const double dt=m->opt.timestep;
    bool locked=false;
    const double springMax=spring[(nt[0]-1)*nt[1]];
    for(int j=0;j<rows;j++){
        double total[5]{},turn[5]{},peak[5]{},pen[5]{},highTorque=0.,torqueSum=0.,meanWave=0.,meanCell=0.,meanSeal=0.,meanShield=0.;
        double inputWork=0,peakVy=0,peakW=0,peakV=0,minGap=1.e6;int contacts=0;
        for(int t=0;t<substeps;t++){
            auto q=d->qpos;auto v=d->qvel;
            const double D=q[0],x=q[1],psi=q[2],y=q[3],u=D-x;
            if(!std::isfinite(D+x+psi+y))throw std::runtime_error("invalid configuration");
            if(history&&D>=stop-1.e-8)locked=true;
            if(D<cells[0])locked=false;
            const double station=prefix+y;
            if(station>springMax+1.e-6)throw std::runtime_error("wave closure outside solved interval");
            const double Fspring=springF.eval(station,1);
            const double Fring=G*ringF.eval(D,1),Fcell=Gcell*count*cellF.eval(D,locked?3:1);
            const double Fem=emiF.eval(D,3);
            const double Frez=muE*emiF.eval(D,2);
            double angle=std::fmod(psi+phase,T);if(angle<0)angle+=T;
            const bool ramp=angle<broad*T;
            const double tooth=height*(ramp?angle/(T*broad):(T-angle)/(T*(1-broad)));
            const double slope=height/(ramp?T*broad:-T*(1-broad));
            const double normal=1./std::hypot(1.,slope/Rface);
            // Smoothly changing external fixture input. Its axial load and torsion
            // can be chosen independently, and it can be physically released.
            double input[6],fraction=(t+.5)/substeps;
            for(int i=0;i<6;i++){const auto r=inputs+6*j+i;input[i]=(1-fraction)*r[0]+fraction*r[6];}
            const double pushCore=input[0],pushSleeve=input[1];
            const double torque=input[2]+input[3]*(input[4]-psi)-input[5]*v[2];
            d->qfrc_applied[0]=1e3*(pushCore+pushSleeve-Fring-Fcell-Fem);
            d->qfrc_applied[1]=-1e3*pushSleeve;
            d->qfrc_applied[2]=1e3*torque;
            d->qfrc_applied[3]=-1e3*Fspring;
            m->dof_frictionloss[0]=1e3*Frez;
            const double power=pushCore*v[0]+pushSleeve*(v[0]-v[1])+torque*v[2];
            mj_step1(m,d);
            Press a{m,d,tau};a.z[0]=d->ncon;
            if(triangles){
                Pose transform{angles(pi,0,psi),{0,0,-u}};
                triangles->scan(transform.inverse());
                triangles->add(m,d,0,2,transform);
                a.gap[0]=triangles->surface.min_d;
            }else a.screw(u,psi,pitch,helix,mid,muT,planes,np,k0,k1);
            a.z[1]=d->ncon;
            a.add(Zone::shoulder,0,1,stop-D,18.96,0.,1.,0.,0.,0.);a.z[2]=d->ncon;
            a.add(Zone::front,1,2,x,seatR,15.95-D,1.,0.,0.,muB);a.z[3]=d->ncon;
            a.add(Zone::back,1,2,play-x,seatR,17.80-D,-1.,0.,0.,muB);a.z[4]=d->ncon;
            a.add(Zone::face,1,3,normal*(y-x-tooth),Rface,20.89-D,-normal,slope/Rface*normal,0.,muF,gearTau);a.z[5]=d->ncon;
            if(a.gap[0]<-.065)throw std::runtime_error("unresolved thread collision");
            minGap=std::min(minGap,a.gap[0]);contacts+=a.z[1]-a.z[0];
            RingContact::step2(m,d);
            for(int g=0;g<5;g++){
                double N=0,M=0;
                for(int k=a.z[g];k<a.z[g+1];k++){
                    double b[6]={},f[3]={};mj_contactForce(m,d,k,b);auto&c=d->contact[k];
                    mju_mulMatTVec3(f,c.frame,b);N+=b[0]*.001;M-=(c.pos[0]*f[1]-c.pos[1]*f[0])*.001;
                }
                peak[g]=std::max(peak[g],N);pen[g]=std::max(pen[g],-a.gap[g]);
                total[g]+=N;turn[g]+=M;
            }
            highTorque=std::max(highTorque,std::abs(torque));torqueSum+=torque;
            meanWave+=Fspring;meanCell+=Fcell;meanSeal+=Fring;meanShield+=Frez;
            peakVy=std::max(peakVy,std::abs(v[3]));peakW=std::max(peakW,std::abs(v[2]));peakV=std::max(peakV,std::abs(v[0]));
            inputWork+=.5*dt*(power+pushCore*v[0]+pushSleeve*(v[0]-v[1])+torque*v[2]);
        }
        *out++=d->time;
        for(int i=0;i<4;i++)*out++=d->qpos[i];
        for(int i=0;i<4;i++)*out++=d->qvel[i];
        for(double x:{torqueSum,meanWave,meanCell,meanSeal,meanShield})*out++=x/substeps;
        for(double x:{highTorque,peakW,peakV,peakVy,inputWork,minGap})*out++=x;
        *out++=contacts;*out++=locked?1:0;
        for(double x:total)*out++=x/substeps;
        for(double x:turn)*out++=x/substeps;
        for(double x:peak)*out++=x;
        for(double x:pen)*out++=1000*x;
    }
    return 0;
 }catch(const std::exception& e){std::snprintf(err,512,"%s at t=%.8g D=%.8g x=%.8g psi=%.8g y=%.8g",e.what(),d->time,d->qpos[0],d->qpos[1],d->qpos[2],d->qpos[3]);return 1;}
}
