// Spatial inextensible discrete rod in SI units. Finite rotations, distributed
// mass, a compliant strain-relief bushing and a passive end support. Internal
// incremental rotations are measured from the manufactured (dressed) bend.
// This file has no access to the controller, key location or socket state.
#pragma once
#include "robot.hpp"
#include "orbit.hpp"
#include "search.hpp"
#include <cmath>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
namespace loom {
using namespace research;
using M=R3;using V=V3;
#ifndef LOOM_REFINE
#define LOOM_REFINE 2
#endif
constexpr int refine=LOOM_REFINE,N=16*refine, block=32, base=96, anchor=base+block*N+32;
constexpr int SIZE=anchor+N*3+32, stride=48+6*N, director=36+3*N, extra=director+3*N;
static_assert(SIZE>=anchor+3*(N+1) && extra+12==stride);
constexpr double PI=3.14159265358979323846, tip_z=31.000000e-3;
inline V operator+(V a,V b){return {a[0]+b[0],a[1]+b[1],a[2]+b[2]};}
inline V operator-(V a,V b){return {a[0]-b[0],a[1]-b[1],a[2]-b[2]};}
inline V operator*(double a,V b){return {a*b[0],a*b[1],a*b[2]};}
inline M operator+(M a,const M& b){for(int i=0;i<9;++i)a[i]+=b[i];return a;}
inline M operator-(M a,const M& b){for(int i=0;i<9;++i)a[i]-=b[i];return a;}
inline M operator*(double a,M b){for(int i=0;i<9;++i)b[i]*=a;return b;}
inline V operator*(const M& a,const V& b){
    return {a[0]*b[0]+a[1]*b[1]+a[2]*b[2],a[3]*b[0]+a[4]*b[1]+a[5]*b[2],a[6]*b[0]+a[7]*b[1]+a[8]*b[2]};
}
inline M operator*(const M& a,const M& b){
    M r;
    for(int j=0;j<3;++j)for(int i=0;i<9;i+=3)r[i+j]=a[i]*b[j]+a[i+1]*b[j+3]+a[i+2]*b[j+6];
    return r;
}
inline V col(const M& q,int i){return {q[i],q[i+3],q[i+6]};}
inline M I(double a){return {a,0,0,0,a,0,0,0,a};}
inline M skew(V a){return {0,-a[2],a[1],a[2],0,-a[0],-a[1],a[0],0};}
inline double dot(V a,V b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
inline double mag(V a){return std::sqrt(dot(a,a));}
inline V cr(V a,V b){return {a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]};}
inline M axial(double tr,double ax,V z){
    const V d=(ax-tr)*z;
    return {tr+d[0]*z[0],d[0]*z[1],d[0]*z[2],d[1]*z[0],tr+d[1]*z[1],d[1]*z[2],d[2]*z[0],d[2]*z[1],tr+d[2]*z[2]};
}
inline M invspd(const M& a){
    const double x=a[0],y=a[4],z=a[8],u=a[1],v=a[2],w=a[5];
    const double A=y*z-w*w,B=v*w-u*z,C=u*w-v*y,D=x*z-v*v,E=u*v-x*w,F=x*y-u*u;
    const double det=x*A+u*B+v*C;
    if(!(x>0&&F>0&&det>0))throw std::runtime_error("rod: lost positive definiteness");
    return (1./det)*M{A,B,C,B,D,E,C,E,F};
}
inline M expmap(V a){
    double t=dot(a,a);
    double s,c;
    if(t<1.e-6){s=1.-t*(1./6.-t/120.);c=.5-t*(1./24.-t/720.);}
    else{double u=std::sqrt(t);s=std::sin(u)/u;c=(1.-std::cos(u))/t;}
    return axial(1.-t*c,1.-t*c+1.,std::sqrt(c)*a)+s*skew(a);
}
inline V logmap(const M& a){
    V r={a[7]-a[5],a[2]-a[6],a[3]-a[1]};
    double t=dot(r,r)*.25;
    if(t<1.e-4&&a[0]+a[4]+a[8]>1.)return (.5+t*(1./12.+t*.0375))*r;
    if(t<1.e-18)throw std::runtime_error("rod: angle singularity");
    return (.5*std::atan2(2*std::sqrt(t),a[0]+a[4]+a[8]-1.)/std::sqrt(t))*r;
}
inline M ortho(const M& a){ // one polar step
    return .5*(a*(I(3.)-transpose(a)*a));
}
inline M getm(const double *y){M q;std::copy_n(y,9,q.data());return q;}
template<size_t n>inline void put(double* p,const std::array<double,n>& a){std::copy_n(a.data(),n,p);}
inline double length(int i){return (i<6*refine?.025:.04)/refine;}
inline double angle(int i){return i<refine?0.:(i<6*refine?(i-refine+.5)*PI/(10.*refine):PI/2.);}
struct HingeLaw {
    // Passive Prandtl-Ishlinskii inversion of Cadiot et al. (2022), Figs 2-3.
    static constexpr double ek=0.04038470399003338, initial=1.5869375293362583;
    static constexpr double k[5]={.478944294222374,.509669819696145,.403671332994697,.119484062837412,.034783315595597};
    static constexpr double r[5]={.005041156222038574,.01948167760153549,.05959376310840736,.2239896411368456,.8226484889828553};
    static V moment(V theta,double *s,double ds,double ratio,double GJ,double& loss){
        const double x=theta[0]/ds,y=theta[1]/ds;
        double dx=x-s[0],dy=y-s[1];s[0]=x;s[1]=y;
        double mx=ek*x,my=ek*y;
        for(int j=0;j<5;++j){
            double& u=s[2+2*j];double& v=s[3+2*j];
            u+=dx;v+=dy;
            const double a=u*u+v*v;
            if(a>r[j]*r[j]){
                const double l=std::sqrt(a),b=r[j]/l;
                loss+=ratio*k[j]*r[j]*(l-r[j])*ds;
                u*=b;v*=b;
            }
            mx+=k[j]*u;my+=k[j]*v;
        }
        return {ratio*mx,ratio*my,GJ*theta[2]/ds};
    }
};
struct Fold {
    M gv,gw;
    V g;
};
struct Load {V f{},m{};};
#include "impulse.hpp"
struct Rod {
    Boundary touch;
    double *y;
    M rest[N],clock;
    double len[N];
    FILE *stream=nullptr;
    explicit Rod(double* p):y(p){
        if(y[22]!=394550. || y[23]<-20 || y[23]>20 || y[24]<=0. || y[25]<=0. || y[26]<=0.)throw std::runtime_error("rod header");
        clock=angles(0.,0.,PI-y[23]);
        for(int i=0;i<N;i++){len[i]=length(i);rest[i]=angles(0.,.5*(angle(i)-angle(i-1)),0.);}
        if(auto f=std::getenv("F_ROD")){
            stream=std::fopen(f,"ab");
            if(!stream)throw std::runtime_error("rod: file");
        }
    }
    ~Rod(){if(stream)std::fclose(stream);}
    double* seg(int i){return y+base+block*i;}
    void init(V mounting,M start){
        V p=mounting;
        put(y+44,p);put(y+56,start);put(y+65,p);
        double rho=0.,x=0.;
        for(int i=0;i<N;i++){
            auto q=start*angles(0.,angle(i),0.);
            put(seg(i),q);
            p=p+len[i]*col(q,2);
            double h=len[i]*sin(angle(i));
            rho+=len[i]*(x+.5*h);x+=h;
        }
        put(y+50,p);put(y+68,start*angles(0.,PI/2.,0.));
        y[53]=rho/x; // equivalent supported length from nominal first moment, m
        y[54]=1.;
    }
    // Penalty on the supported work surface. Nodal approximations, with an
    // implicit normal impulse and regularised Coulomb friction. The distant
    // support is not an infinite floor outside this finite table.
    void bed(V p,V rate,double dt,M& A,V& a,double& contact) const {
        const double radius=.001*y[32];
        double overlap=y[87]+radius-p[2];
        if(overlap<=0.||p[0]<.15||p[0]>.95||std::abs(p[1])>.45)return;
        constexpr double k=12000.,d=5.,mu=.30;
        double normal=std::max(0.,k*overlap-d*rate[2]);
        if(normal<=0.)return;
        const double stick=mu*normal/std::sqrt(.003*.003+rate[0]*rate[0]+rate[1]*rate[1]);
        A[0]+=dt*stick;A[4]+=dt*stick;A[8]+=dt*(d+dt*k);
        a[2]-=dt*k*overlap;
        contact+=normal;
    }
    Load step(V mount,M start,V v0,V w0,double gravity,double dt,double t,bool record){
        const double mass=y[24],GJ=y[25],ratio=y[26],car=y[27],bal=y[28],returnK=y[29],damp=y[30];
        V g{0.,0.,gravity}; 
        const bool orbit=y[91]==1.;
        station_frame::Field acceleration(t);
        M R[N]; V x[N+1]; x[0]=v3(y+44);
        for(int i=0;i<N;i++){
            R[i]=getm(seg(i));x[i+1]=x[i]+len[i]*col(R[i],2);
        }
        if(record && touch.surface)touch.locate(x,y[32],y[37]);
        // The support has a finite moving mass. A counterbalance acts at the
        // distant termination only. In zero gravity the counterweight is absent.
        const V displacement=x[N]-v3(y+50);
        V support=-(bal*gravity*(car+mass*y[53]))*V{0,0,1}-returnK*displacement-damp*v3(y+47);
        // Bounded periodic orienting torque of the end guide. Using a
        // principal rotation logarithm here would jump at 180 degrees.
        M Qend=R[N-1]*transpose(getm(y+68));
        V terminal_torque=(-.5*y[31]/(1.+.5*len[N-1]*y[31]/GJ))*V{Qend[7]-Qend[5],Qend[2]-Qend[6],Qend[3]-Qend[1]};
        M A=I(car+dt*(damp+dt*returnK)),B{},C=I(dt*dt*y[31]/(1.+.5*len[N-1]*y[31]/GJ));
        const V gtip=orbit?acceleration.at(x[N],v3(y+47)):g;
        V a=(-car)*v3(y+47)-dt*(car*gtip+support+damp*v3(y+47)),c=(-dt)*terminal_torque;
        if(orbit)y[95]=std::max(y[95],mag(gtip));
        double contact=0.;bed(x[N],v3(y+47),dt,A,a,contact);
        Fold sf[N];
        V M0{};M D0{};
        double maxk=0.,twist=0.,loss=0.,vpeak=0.,maxrot=0.;
        for(int i=N-1;i>=0;--i){
            const double h=len[i],m=h*mass+(i<refine?y[39]/refine:0.);
            const M& q=R[i];
            const M prior=(i?R[i-1]:start);
            // Split the intrinsic rotation symmetrically so the twist
            // strain is expressed along the hinge bisector.
            const M target=prior*rest[i];
            const V axis=col(q,2),arm=h*axis;
            const M L=(-1.)*skew(arm); // endpoint velocity v + L*w
            const M T=transpose(L);
            const M AL=A*L;
            const M B0=AL+B;
            C=C+T*B0+transpose(B)*L;
            c=c+T*a;
            B=B0;
            double* s=seg(i);
            const double r=(i>=refine?y[32]:.5*(y[32]+y[37]))*.001;
            const M J=axial(m*(h*h/12.+r*r*.25),m*r*r*.5,axis);
            const V vm=v3(s+9),w=v3(s+12);
            const auto gmid=orbit?acceleration.at(.5*(x[i]+x[i+1]),vm):g;
            if(orbit)y[95]=std::max(y[95],mag(gmid));
            const V b=(-m)*(vm+dt*gmid);
            A=A+I(m);B=B+(.5*m)*L;C=C+J+(.25*m)*(T*L);
            a=a+b; c=c+.5*(T*b)-J*w+dt*cr(w,J*w);
            if(orbit)c=c-dt*acceleration.moment(J,w);
            bed(x[i],vm-.5*cr(w,arm),dt,A,a,contact);
            // Log strain in the stress-free distal material frame. Convert
            // its dual back to spatial torque with the left Jacobian.
            const V th=logmap(transpose(target)*q*transpose(rest[i]));
            V force;M D;
            double ds=i?.5*(len[i-1]+h):.5*h;
            if(i){
                force=HingeLaw::moment(th,s+15,ds,ratio,GJ,loss);
                D=axial(dt*(.00075+dt*HingeLaw::initial*ratio/ds),dt*(.00008+dt*GJ/ds),col(target,2));
                const V z=logmap(transpose(prior)*q);
                maxk=std::max(maxk,std::sqrt(z[0]*z[0]+z[1]*z[1])/ds);
            }else{
                const double roll=1./(1./y[34]+ds/GJ);
                force={y[33]*th[0],y[33]*th[1],roll*th[2]};
                D=axial(dt*(.006+dt*y[33]),dt*(.001+dt*roll),col(target,2));
                maxrot=mag(th);
            }
            twist+=th[2];
            const V tmp=cr(th,force);
            const V moment=target*(force+.5*tmp+(1./12.+dot(th,th)/720.)*cr(th,tmp));
            if(!i){M0=moment;D0=D;}
            // Condense angular velocity of this link from the distal end.
            M H=invspd(C+D);
            if(!touch.cs.empty())touch.block[i]={H,B,D,T};
            auto& sfx=sf[i];
            sfx.gv=(-1.)*(H*transpose(B));sfx.gw=H*D;sfx.g=(-1.)*(H*(c+dt*moment));
            A=A+B*sfx.gv;
            a=a+B*sfx.g;
            B=B*sfx.gw;
            C=D-D*sfx.gw;
            c=(-dt)*moment-D*sfx.g;
        }
        const double K=y[35],Cd=y[36],Q=dt*(Cd+dt*K);
        const V extension=x[0]-mount;
        V v=invspd(A+I(Q))*(Q*v0-dt*K*extension-a-B*w0);
        if(!touch.cs.empty())touch.solve(sf,x,invspd(A+I(Q)),v,w0,dt);
        Load load{K*extension+(Cd+dt*K)*(v-v0),M0};
        V parent=w0;
        put(y+44,x[0]+dt*v);
        for(int i=0;i<N;++i){
            auto& sf0=sf[i];
            V omega=sf0.gv*v+sf0.gw*parent+sf0.g;
            if(!i)load.m=load.m+(1./dt)*(D0*(omega-w0));
            V diff=len[i]*cr(omega,col(R[i],2));
            auto s=seg(i);
            put(s,ortho(expmap(dt*omega)*R[i]));
            put(s+9,v+.5*diff);put(s+12,omega);
            parent=omega;
            v=v+diff; vpeak=std::max(vpeak,dot(v,v));
        }
        put(y+47,v);
        if(!(mag(load.f)<2000.&&mag(load.m)<100.&&vpeak<1.e5))throw std::runtime_error("rod dynamic divergence");
        if(record){
            y[88]=std::max(y[88],contact);if(contact>0.)y[89]+=dt;
            y[77]+=loss;y[78]=std::max(y[78],maxk);y[79]=std::max(y[79],mag(load.f));
            y[80]=std::max(y[80],mag(load.m));y[81]=std::max(y[81],std::abs(twist));
            y[82]=std::max(y[82],mag(extension));y[83]=std::max(y[83],maxrot);
            y[84]=std::max(y[84],std::sqrt(vpeak));
            // Bound the movement of each material point between output frames
            // using actual nodal displacements at each solver step.
            const int index=int(std::floor(t*240.+1.e-5));
            if(y[86]>0.)for(int i=0;i<=N;++i){
                const double diff=mag(x[i]-v3(y+anchor+3*i));
                y[85]=std::max(y[85],diff);
                if(i<=refine)y[90]=std::max(y[90],diff);
            }
            if(!y[86]||index>=int(y[86])){
                if(stream){
                    double row[stride]={t,dt,twist,maxk,mag(extension),maxrot,loss,y[77],y[85],std::sqrt(vpeak)};
                    put(row+10,load.f);put(row+13,load.m);put(row+16,support);put(row+19,terminal_torque);
                    row[director-1]=y[90];row[22]=y[78];row[23]=y[79];row[24]=y[80];row[25]=y[81];row[26]=y[82];row[27]=y[83];
                    row[28]=y[84];row[29]=y[53];row[30]=y[32];row[31]=y[8];
                    for(int i=0;i<=N;++i)put(row+32+3*i,1000.*x[i]);
                    for(int i=0;i<N;++i)put(row+director+3*i,col(R[i],0));
                    put(row+extra,1000.*mount);put(row+extra+3,v0);put(row+extra+6,w0);
                    row[extra+9]=gravity;row[extra+10]=mag(displacement);row[extra+11]=contact;
                    if(std::fwrite(row,sizeof(row),1,stream)!=1)throw std::runtime_error("rod: write");
                }
                y[86]=index+1;y[85]=0.;y[90]=0.;
                for(int i=0;i<=N;++i)put(y+anchor+3*i,x[i]);
            }
        }
        return load;
    }
    Load advance(const mjModel* m,mjData* d,int tool,const Pose& h){
        touch.model=m;touch.md=d;
        const M start=h.r*clock;
        const V arm=tip_z*col(h.r,2),mount=.001*h.p+arm;
        auto vel=d->qvel+m->jnt_dofadr[m->body_jntadr[tool]];
        const V omega=h.r*v3(vel+3),v=.001*v3(vel)+cr(omega,arm);
        const double g=m->opt.gravity[2]*.001;
        if(!y[54]){
            y[87]=d->mocap_pos[5]*.001;
            init(mount,start);
            if(g!=0.)for(int i=0;i<3840;++i)step(mount,start,{},{},g,1./1920.,0.,false);
        }
        return step(mount,start,v,omega,g,m->opt.timestep,d->time,true);
    }
};
} // namespace loom
