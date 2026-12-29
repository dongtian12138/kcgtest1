// Three independent coordinates, no robot policy, no commanded advance.
// Backward Euler with unilateral normal compliance and projected tangential stretch.
// Coordinates are D (core), S (nut), clockwise angle.
// Internal mass units N s^2/mm and N mm s^2. Interfaces are N, mm, N mm, rad, s.
#include <array>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <limits>
using namespace std;
namespace {
constexpr double pi=3.14159265358979323846;
using V=array<double,3>;
using M=array<V,3>;
struct Curve{
    const double* t;int rows,cols;
    double at(double x,int col,double *tangent=nullptr)const{
        if(tangent)*tangent=0.;
        if(x<t[0])return 0.;
        if(x>=t[(rows-1)*cols])return t[(rows-1)*cols+col];
        int a=0,b=rows-1;
        while(b-a>1){int j=(a+b)/2;if(x>=t[j*cols])a=j;else b=j;}
        const double* p=t+a*cols;
        const double k=(p[cols+col]-p[col])/(p[cols]-p[0]);
        if(tangent)*tangent=k;
        return p[col]+(x-p[0])*k;
    }
};
inline double dot(const V&x,const V&y){double a=0;for(int i=0;i<3;i++)a+=x[i]*y[i];return a;}
inline void add(V&x,const V&y,double a){for(int i=0;i<3;i++)x[i]+=a*y[i];}
inline void outer(M&A,const V&x,const V&y,double a){for(int i=0;i<3;i++)if(x[i]!=0.)add(A[i],y,x[i]*a);}
inline V solve(M a,V b){
    for(int j=0;j<3;j++){
        int best=j;for(int i=j+1;i<3;i++)if(abs(a[i][j])>abs(a[best][j]))best=i;
        if(best!=j){swap(a[j],a[best]);swap(b[j],b[best]);}
        if(abs(a[j][j])<1.e-25)throw runtime_error("singular tangent");
        for(int i=j+1;i<3;i++){
            const double z=a[i][j]/a[j][j];
            for(int k=j+1;k<3;k++)a[i][k]-=z*a[j][k];
            b[i]-=z*b[j];
        }
    }
    for(int j=2;j>=0;j--){for(int k=j+1;k<3;k++)b[j]-=a[j][k]*b[k];b[j]/=a[j][j];}
    return b;
}
struct Contact{
    double gap=1.e5,mu=0,kn=0,kt=0,bn=0,en=0,last=0,N=0,T=0,backlimit=-1.;
    V n{},t{};
    void set(double g,const V&jn,const V&jt,double u,double k,double tangential,double old,const V&mass,double dt,double ratio){
        gap=g;n=jn;t=jt;mu=u;kn=k;kt=tangential;last=old;
        double inv=0.;for(int i=0;i<3;i++)inv+=n[i]*n[i]/mass[i];
        const double damping=2.*ratio*sqrt(kn/inv);
        // Dissipate only the portion of normal motion after first touch.
        bn=-kn*g-damping*max(g,0.)/dt;en=kn*dt+damping;
    }
    void friction(const V&axis,double limit,double old,double k,double out=-1.){
        backlimit=out;
        n={};t=axis;bn=limit;mu=1.;kt=k;last=old;
    }
    void apply(V&r,M&A,const V&v,double dt){
        N=bn-en*dot(n,v);T=0.;
        if(N<=0.){N=0.;return;}
        add(r,n,-N);outer(A,n,n,en);
        if(mu<=0.||kt<=0.)return;
        T=-kt*(last+dt*dot(t,v));
        if(backlimit>=0.){
            // Sliding bounds are two projections of the same Coulomb cone.
            // A shoulder on the pin nose changes both normal and tangential load.
            if(T>backlimit)T=backlimit;
            else if(T< -N)T= -N;
            else outer(A,t,t,dt*kt);
        }else if(abs(T)>mu*N){
            const double sign=copysign(mu,T);
            T=sign*N;
            outer(A,t,n,sign*en);
        }else outer(A,t,t,dt*kt);
        add(r,t,-T);
    }
    double stretch()const{return kt>0.?-T/kt:0.;}
    double moment()const{return n[2]*N+t[2]*T;}
};
enum Parameter { PITCH,LEVER,RADIUS,STOP,PLAY,COLLAR,PERIOD,PHASE,MU_THREAD,MU_BEARING,MU_SHIELD,MU_PIN,
     G_SEAL,G_LIP,K_TH,K_B,K_S,K_CLUTCH,K_SHIELD,K_PIN,DAMP,TANGENT,GRAVITY,M_BODY,M_RING,J_RING,GEAR_SCALE };
struct Tables {
    Curve lock,seal,lip,shield,pin;
    const double* planes;
    int np,k0,k1;
};
struct State {
    V q{},v{};
    double stretch[7]{};
    bool seated=false;
};
struct Step {
    M H{};V b{};
    Contact C[7];
    double lip=0,seal=0,elastic=0,normal=0,emi=0,cam=0,f1=0,f2=0,d1=0,d2=0;
    void begin(const State&z,const V&m,const double*u,const Tables&tab,const double*p,double dt){
        const double D=z.q[0],S=z.q[1],th=z.q[2],x=D-S;
        const double h=p[LEVER],R=p[RADIUS],rr=p[COLLAR],ratio=p[DAMP],mt=p[TANGENT];
        // Quasi-static axial springs sampled at the current pose. Positive net stiffness is implicit.
        double kl,ks,ke;
        lip=128.*p[G_LIP]*tab.lip.at(D,z.seated?3:1,&kl);
        seal=p[G_SEAL]*tab.seal.at(D,1,&ks);
        elastic=128.*tab.pin.at(D,2,&ke);normal=128.*tab.pin.at(D,1);
        double angle=fmod(th+p[PHASE],p[PERIOD]);if(angle<0.)angle+=p[PERIOD];
        const double amp=p[GEAR_SCALE];
        double kg;
        cam=amp*tab.lock.at(angle,3,&kg);
        double fw=amp*tab.lock.at(angle,4),bw=amp*tab.lock.at(angle,5);
        d1=tab.lock.at(angle,1);d2=tab.lock.at(angle,2);
        f1=amp*tab.lock.at(angle,6);f2=amp*tab.lock.at(angle,7);
        emi=tab.shield.at(D,2);
        b={u[0]-seal-lip-elastic-tab.shield.at(D,3),u[1],u[2]+u[3]*(u[4]-th)-cam};
        for(int i=0;i<3;i++){
            H[i][i]=m[i]/dt;
            b[i]+=z.v[i]*H[i][i]+(i!=2?m[i]*p[GRAVITY]:0.);
        }
        H[0][0]+=dt*max(0.,128.*(p[G_LIP]*kl+ke)+p[G_SEAL]*ks);
        H[1][1]+=u[6];H[2][2]+=u[5]+dt*(u[3]+max(0.,amp*kg));
        // Exact coaxial BB/DD obstacle from the finite face ends.
        const double pitch=p[PITCH];
        double phase=fmod(h*th,pitch);if(phase<0.)phase+=pitch;
        double best=1e20;int edge=0;
        for(int j=tab.k0;j<=tab.k1;j++){
            double T=phase+j*pitch,dist=-1e20;int near=0;
            for(int i=0;i<tab.np;i++){
                auto*w=tab.planes+3*i;double a=w[0]*T+w[1]*S+w[2];
                if(a>dist){dist=a;near=i;}
            }
            if(dist<best){best=dist;edge=near;}
        }
        const double*w=tab.planes+3*edge;
        double nz=w[1],nt=w[0]*h/R,rad=abs(abs(w[0])-sqrt(.5))<1.e-7?abs(nz)/sqrt(3.):0.;
        const double s=hypot(nz,nt),a=hypot(s,rad);
        C[0].set(best/a,{0,nz/a,nt*R/a},{0,nt/s,-nz*R/s},p[MU_THREAD],p[K_TH],mt*p[K_TH],z.stretch[0],m,dt,ratio);
        C[1].set(p[STOP]-D,{-1,0,0},{},0,p[K_S],0,0,m,dt,ratio);
        C[2].set(x,{1,-1,0},{0,0,rr},p[MU_BEARING],p[K_B],mt*p[K_B],z.stretch[2],m,dt,ratio);
        C[3].set(p[PLAY]-x,{-1,1,0},{0,0,rr},p[MU_BEARING],p[K_B],mt*p[K_B],z.stretch[3],m,dt,ratio);
        // Conservative part of brake load was applied above. These are sliding bounds only.
        C[4].friction({0,0,1},fw,z.stretch[4],p[K_CLUTCH],bw);
        C[5].friction({1,0,0},emi*p[MU_SHIELD],z.stretch[5],p[K_SHIELD]);
        const double slope=tab.pin.at(D,4),mu=p[MU_PIN],limit=normal*mu*(1.+slope*slope);
        C[6].friction({1,0,0},limit/(1.-mu*slope),z.stretch[6],128*p[K_PIN],limit/(1.+mu*slope));
    }
    int equilibrate(V&v,double dt){
        auto eval=[&](const V&t,V&r,M&J){
            J=H;
            for(int j=0;j<3;j++)r[j]=dot(H[j],t)-b[j];
            for(auto& c:C)c.apply(r,J,t,dt);
            return max({abs(r[0]),abs(r[1]),.05*abs(r[2])});
        };
        V r{};M J{};
        for(int j=0;j<20;j++){
            double L=eval(v,r,J);
            if(L<2.e-8)return j+1;
            auto dx=solve(J,r);
            V trial=v;add(trial,dx,-1.);
            double t=eval(trial,r,J);
            if(t>=L)for(double k=.5;k>=.015625;k*=.5){
                V q=v;add(q,dx,-k);
                double d=eval(q,r,J);
                if(d<t){trial=q;t=d;}
                if(d<L*.7)break;
            }
            v=trial;
        }
        return -1;
    }
};
struct Stats {
    double mean[16]{},peak[9]{},minimum=1.e6,work=0.;
    int split=0,iter=0;
};
struct Engine{
    const double *p;V mass;Tables table;
    void step(State&z,const double*u,double dt,Stats&s,int depth=0)const{
        Step a{};a.begin(z,mass,u,table,p,dt);
        V v=z.v;int it=a.equilibrate(v,dt);
        if((it<0||abs(v[2])*dt>.01*p[PERIOD])&&depth<10){
            s.split++;step(z,u,.5*dt,s,depth+1);step(z,u,.5*dt,s,depth+1);return;
        }
        if(it<0)throw runtime_error("no equilibrium");
        V q=z.q;add(q,v,dt);
        if(!isfinite(q[0]+q[1]+q[2]))throw runtime_error("non-finite coordinates");
        if(a.C[0].gap<-.08)throw runtime_error("thread overlap outside range");
        if(q[0]>=p[STOP])z.seated=true;
        if(q[0]<table.lip.t[0])z.seated=false;
        for(int j=0;j<7;j++)z.stretch[j]=a.C[j].stretch();
        double torque=u[2]+u[3]*(u[4]-q[2])-u[5]*v[2];
        s.work+=dt*(u[0]*v[0]+(u[1]-u[6]*v[1])*v[1]+torque*v[2]);
        s.iter=max(s.iter,it);s.minimum=min(s.minimum,a.C[0].gap);
        double avg[]={torque,a.C[0].N,a.C[1].N,a.C[2].N,a.C[3].N,a.lip,a.seal,a.normal,a.elastic-a.C[6].T,
            a.emi,a.cam-a.C[4].T,a.C[0].moment(),a.d1,a.d2,a.f1,a.f2};
        double peak[]={abs(torque),a.C[0].N,a.C[1].N,max(a.C[2].N,a.C[3].N),abs(a.elastic-a.C[6].T),abs(a.cam-a.C[4].T),abs(v[2]),abs(v[0]),abs(v[1])};
        for(int i=0;i<16;i++)s.mean[i]+=avg[i]*dt;
        for(int i=0;i<9;i++)s.peak[i]=max(s.peak[i],peak[i]);
        z.q=q;z.v=v;
    }
};
}
extern "C" int advance(double*state,const double*p,const double*planes,int ns,int lo,int hi,const int*k,
 const double*lock,const double*seal,const double*lip,const double*shield,const double*pin,
 const double*input,double*output,int rows,double dt,int steps,int stop,char*message){
    State z{};int j=0;
    try{
        if(rows<1||steps<=0||dt<=0.)throw runtime_error("invalid time");
        Engine e{p,{p[M_BODY],p[M_RING],p[J_RING]},
            {{lock,k[0],12},{seal,k[1],5},{lip,k[2],5},{shield,k[3],4},{pin,k[4],8},planes,ns,lo,hi}};
        for(int i=0;i<3;i++){z.q[i]=state[i];z.v[i]=state[i+3];}
        for(int i=0;i<7;i++)z.stretch[i]=state[i+6];
        z.seated=state[13]>.5;
        for(;j<rows;j++){
            Stats s{};
            for(int l=0;l<steps;l++){
                double f=(l+.5)/steps,u[7];
                for(int m=0;m<7;m++)u[m]=input[7*j+m]*(1.-f)+input[7*j+7+m]*f;
                e.step(z,u,dt/steps,s);
            }
            *output++=state[14]+(j+1)*dt;
            for(const V&a:{z.q,z.v}){*output++=a[0];*output++=a[0]-a[1];*output++=a[2];}
            for(auto x:s.mean)*output++=x/dt;
            for(auto x:s.peak)*output++=x;
            *output++=s.minimum;*output++=s.work;*output++=s.split;*output++=s.iter;
            *output++=e.table.pin.at(z.q[0],1)>0.?128.:0.;*output++=z.seated;
            if(stop && state[0]>0&&z.q[0]<=0&&z.q[1]<=0){j++;break;}
        }
        for(int i=0;i<3;i++){state[i]=z.q[i];state[i+3]=z.v[i];}
        for(int i=0;i<7;i++)state[i+6]=z.stretch[i];
        state[13]=z.seated;state[14]+=dt*j;
        return j;
    }catch(const exception&e){
        snprintf(message,512,"%s D=%.7f x=%.7f phi=%.7f at %.6f",e.what(),z.q[0],z.q[0]-z.q[1],z.q[2],state[14]+dt*j);
        return -1;
    }
}
