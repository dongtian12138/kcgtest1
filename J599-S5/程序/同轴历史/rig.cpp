// Four axial/rotational coordinates, no robot policy, no commanded advance.
// Backward Euler with unilateral normal compliance and projected tangential stretch.
// Coordinates are D (core), S (nut), clockwise angle, B (moving face disk).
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
using V=array<double,4>;
using M=array<V,4>;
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
inline double dot(const V&x,const V&y){double a=0;for(int i=0;i<4;i++)a+=x[i]*y[i];return a;}
inline void add(V&x,const V&y,double a){for(int i=0;i<4;i++)x[i]+=a*y[i];}
inline void outer(M&A,const V&x,const V&y,double a){for(int i=0;i<4;i++)if(x[i]!=0.)add(A[i],y,x[i]*a);}
inline V solve(M a,V b){
    for(int j=0;j<4;j++){
        int best=j;for(int i=j+1;i<4;i++)if(abs(a[i][j])>abs(a[best][j]))best=i;
        if(best!=j){swap(a[j],a[best]);swap(b[j],b[best]);}
        if(abs(a[j][j])<1.e-25)throw runtime_error("singular tangent");
        for(int i=j+1;i<4;i++){
            const double z=a[i][j]/a[j][j];
            for(int k=j+1;k<4;k++)a[i][k]-=z*a[j][k];
            b[i]-=z*b[j];
        }
    }
    for(int j=3;j>=0;j--){for(int k=j+1;k<4;k++)b[j]-=a[j][k]*b[k];b[j]/=a[j][j];}
    return b;
}
struct Contact{
    double gap=1.e5,mu=0,kn=0,kt=0,bn=0,en=0,last=0,N=0,T=0,backlimit=-1.;
    V n{},t{};
    void set(double g,const V&jn,const V&jt,double u,double k,double tangential,double old,const V&mass,double dt,double ratio){
        gap=g;n=jn;t=jt;mu=u;kn=k;kt=tangential;last=old;
        double inv=0.;for(int i=0;i<4;i++)inv+=n[i]*n[i]/mass[i];
        const double damping=2.*ratio*sqrt(kn/inv);
        // Dissipate only the portion of normal motion after first touch.
        bn=-kn*g-damping*max(g,0.)/dt;en=kn*dt+damping;
    }
    void friction(double limit,double old,double k,double out=-1.){
        backlimit=out;
        n={};t={1.,0.,0.,0.};bn=limit;mu=1.;kt=k;last=old;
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
struct Step{
    V mass{},b{};M H{};Contact c[8],rim;
    bool clamp_core=false; // S5 bench adapter, off on every mated S3 run
    double wave=0,lip=0,seal=0,shield=0,press=0,pin_normal=0,pin_elastic=0;
    void prepare(const double *p,const Curve*curve,const double* planes,int np,int k0,int k1,
                const double* u,const V&q,const V&v,const double*stretch,double dt,bool returning) {
        clamp_core=(p[38]!=0.);
        const double D=q[0],S=q[1],theta=q[2],B=q[3];
        const double pitch=p[0],h=p[1],R=p[2],stop=p[3],play=p[4],rc=p[5],period=p[6],height=p[7],broad=p[8],pre=p[9];
        const double ratio=p[28],mt=p[29],kt=p[22],kb=p[23],ks=p[24],kf=p[25],gravity=p[26];
        const double closure=pre+B-S;
        if(closure>curve[0].t[(curve[0].rows-1)*curve[0].cols]+1.e-7)throw runtime_error("compression beyond validated washer travel");
        double kw,kr,kl;
        wave=curve[0].at(closure,1,&kw);
        seal=curve[1].at(D,1,&kr)*p[14];lip=curve[2].at(D,returning?3:1,&kl)*p[15]*p[20];
        shield=p[13]*curve[3].at(D,2);press=curve[3].at(D,3);
        b={u[0]-seal-lip-press,u[1]+wave,u[2]+u[3]*(u[4]-theta),-wave};
        for(int i=0;i<4;i++){
            if(i!=2)b[i]+=mass[i]*gravity;
            H[i][i]=mass[i]/dt;b[i]+=H[i][i]*v[i];
        }
        H[0][0]+=dt*max(0.,kr*p[14]+kl*p[15]*p[20]);
        if(p[35]>0.){
            const double nr=p[35],mu=p[36];
            double ke=0.;
            pin_normal=nr*curve[4].at(D,1);
            pin_elastic=nr*curve[4].at(D,2,&ke);
            const double slope=curve[4].at(D,4);
            const double drag=pin_normal*mu*(1.+slope*slope);
            c[7].friction(drag/(1.-mu*slope),stretch[7],nr*p[37],drag/(1.+mu*slope));
            b[0]-=pin_elastic;
            H[0][0]+=dt*max(0.,nr*ke);
        }
        H[2][2]+=u[3]*dt+u[5];H[1][1]+=u[6];
        const V spring{0,-1,0,1};outer(H,spring,spring,max(0.,kw)*dt+p[27]);
        const double x=D-S;
        // The plate only supports the outer part of the washer. The inner
        // edge can flex past the .05 mm space to the body shoulder. A single
        // elastic penalty represents its incremental energy when constrained.
        // Gradient in D,S,theta,B is exact on each interpolation segment.
        if(p[16]>0){
            double du=0,offset=curve[0].at(closure,9,&du);
            rim.set(x+p[17]+offset,{1.,-1.-du,0.,du},{},0.,p[16],0.,0.,mass,dt,0.);
        }
        // Thread configuration obstacle. Eliminate the common contact radius from
        // finite BB and DD solids. Each sector gives a convex exclusion polygon.
        // The lead enters this geometry only; all velocities are independent.
        double phase=fmod(h*theta,pitch);if(phase<0)phase+=pitch;
        double best=1.e8;int plane=0;
        for(int k=k0;k<=k1;k++){
            double d=-1.e9;int id=0;double a=phase+k*pitch;
            for(int i=0;i<np;i++){
                const double* w=planes+3*i;
                double s=w[0]*a+w[1]*S+w[2];
                if(s>d){d=s;id=i;}
            }
            if(d<best){best=d;plane=id;}
        }
        const double *w=planes+3*plane;
        const double nz=w[1],nt=w[0]*h/R,rad=abs(abs(w[0])-sqrt(.5))<1e-7?abs(nz)/sqrt(3.):0.;
        const double s=hypot(nz,nt),a=hypot(s,rad);
        c[0].set(best/a,{0,nz/a,nt*R/a,0},{0,nt/s,-nz*R/s,0},p[10],kt,mt*kt,stretch[0],mass,dt,ratio);
        c[1].set(stop-D,{-1,0,0,0},{},0,ks,0,0,mass,dt,ratio);
        c[2].set(x,{1,-1,0,0},{0,0,p[18],0},p[11],kb,mt*kb,stretch[2],mass,dt,ratio);
        c[3].set(play-x,{-1,1,0,0},{0,0,p[18],0},p[11],kb,mt*kb,stretch[3],mass,dt,ratio);
        // Both flanks at a tooth valley can carry load. No direction flag
        // changes the friction coefficient or disables the detent.
        const double th=theta+p[19];double t=th-period*floor(th/period);if(t>broad*period)t-=period;
        for(int j=0;j<2;j++){
            double slope=height/(j?-period*(1.-broad):period*broad);
            double f=1./hypot(1.,slope/rc),b=f*slope/rc;
            c[4+j].set((B-D-slope*t)*f,{-f,0,-slope*f,f},{-b,0,rc*f,b},p[12],kf,mt*kf,stretch[4+j],mass,dt,ratio);
        }
        c[6].friction(shield,stretch[6],p[30]);
    }
    bool step(V&v,double dt,int&iterations){
        auto norm=[](V r){return max({abs(r[0]),abs(r[1]),.05*abs(r[2]),abs(r[3])});};
        auto eval=[&](const V&u,V &r,M&A){
            A=H;for(int i=0;i<4;i++)r[i]=dot(H[i],u)-b[i];
            for(auto&z:c)z.apply(r,A,u,dt);
            rim.apply(r,A,u,dt);
            if(clamp_core) {
                r[0]=mass[0]/dt*u[0]; A[0]={mass[0]/dt,0.,0.,0.};
            }
            return norm(r);
        };
        V r{};M a{};
        for(int j=0;j<20;j++){
            iterations=j+1;
            const double l=eval(v,r,a);
            if(l<2.e-8)return true;
            auto corr=solve(a,r);V test=v;add(test,corr,-1.);
            double t=eval(test,r,a);
            if(t>=l){
                // Use the best backtracking fraction if contact branches switch.
                for(double scale=.5;scale>=.015625;scale*=.5){
                    V tmp=v;add(tmp,corr,-scale);
                    double q=eval(tmp,r,a);
                    if(q<t){t=q;test=tmp;}
                    if(q<l*.7)break;
                }
            }
            v=test;
        }
        return false;
    }
};
struct Body{
    V q{},v{};double tang[8]{};bool seated=false;
};
struct Interval{
    double N[5]{},M[5]{},peak[5]{},pen[5]{},torqueMax=0,torque=0,wave=0,cell=0,seal=0,friction=0;
    double work=0,vmax=0,wmax=0,cammax=0,mingap=1e6,transfer=0,maxTransfer=0;
    double pinNormal=0,pinElastic=0,pinFriction=0,pinPeak=0;
    int contacts=0,splits=0,iterations=0;
};
struct Engine{
    const double*p;const Curve*curve;const double* planes;int np,k0,k1;V mass;
    void advance(Body&z,const double* u,double dt,Interval&stats,int level=0){
        Step trial{};trial.mass=mass;
        trial.prepare(p,curve,planes,np,k0,k1,u,z.q,z.v,z.tang,dt,z.seated&&p[21]!=0.);
        V next=z.v;int iter=0;
        bool ok=trial.step(next,dt,iter);
        V q=z.q;add(q,next,dt);
        // Resolve a change of the active tooth or entry facet adaptively.
        const double angle=z.q[2]+p[19],nextangle=q[2]+p[19];
        const bool jump=floor(angle/p[6]-p[8])!=floor(nextangle/p[6]-p[8]);
        if((!ok||(jump&&level<5)||abs(next[2])*dt>p[6]*.02)&&level<10){
            ++stats.splits;
            advance(z,u,dt*.5,stats,level+1);advance(z,u,dt*.5,stats,level+1);return;
        }
        if(!ok)throw runtime_error("no contact equilibrium");
        if(!isfinite(q[0]+q[1]+q[2]+q[3]))throw runtime_error("nonfinite pose");
        if(q[0]>=p[3])z.seated=true;
        if(q[0]<curve[2].t[0])z.seated=false;
        for(int i=0;i<8;i++)z.tang[i]=trial.c[i].stretch();
        for(int i=0;i<5;i++){
            auto& c=trial.c[i];bool cam=i==4;
            const double load=c.N+(cam?trial.c[5].N:0.);
            stats.N[i]+=dt*load;stats.M[i]+=dt*(c.moment()+(cam?trial.c[5].moment():0.));
            stats.peak[i]=max(stats.peak[i],load);
            stats.pen[i]=max(stats.pen[i],-min(c.gap,cam?trial.c[5].gap:c.gap));
        }
        if(trial.c[0].N>0)stats.contacts++;
        if(trial.c[0].gap<-.08)throw runtime_error("thread overlap out of range");
        stats.mingap=min(stats.mingap,trial.c[0].gap);
        stats.iterations=max(stats.iterations,iter);
        const double moment=u[2]+u[3]*(u[4]-q[2])-u[5]*next[2];
        stats.torqueMax=max(stats.torqueMax,abs(moment));stats.torque+=dt*moment;
        stats.transfer+=dt*trial.rim.N;stats.maxTransfer=max(stats.maxTransfer,trial.rim.N);
        stats.wave+=dt*(trial.wave-trial.rim.n[3]*trial.rim.N);stats.cell+=dt*trial.lip;stats.seal+=dt*trial.seal;
        stats.friction+=dt*trial.shield;
        stats.pinNormal+=dt*trial.pin_normal;
        stats.pinElastic+=dt*trial.pin_elastic;
        stats.pinFriction-=dt*trial.c[7].T;
        stats.pinPeak=max(stats.pinPeak,abs(trial.pin_elastic-trial.c[7].T));
        stats.work+=dt*(u[0]*next[0]+(u[1]-u[6]*next[1])*next[1]+moment*next[2]);
        stats.vmax=max(stats.vmax,abs(next[0]));stats.wmax=max(stats.wmax,abs(next[2]));
        stats.cammax=max(stats.cammax,abs(next[3]-next[1]));
        z.v=next;z.q=q;
    }
};
}
extern "C" int run_rig(const double*p,const double*planes,int np,int k0,int k1,const int*nt,
    const double*spring,const double*ringseal,const double*cells,const double*emi,const double*pin,
    const double*inputs,int rows,int substeps,double duration,const double* q,const double* v,double*out,char*err,int stop_on_exit,int*produced,double*memory){
    Body b{};int j=0;
    try{
        if(rows<1||substeps<1||duration<=0)throw runtime_error("size");
        Curve curve[]={{spring,nt[0],nt[1]},{ringseal,nt[2],nt[3]},{cells,nt[4],nt[5]},{emi,nt[6],nt[7]},{pin,nt[8],nt[9]}};
        auto coords=[](const double*x)->V{return {x[0],x[0]-x[1],x[2],x[0]-x[1]+x[3]};};
        b.q=coords(q);b.v=coords(v);
        if(memory[16]>0){
            for(int i=0;i<7;i++)b.tang[i]=memory[i];
            b.seated=memory[7]>0;b.tang[7]=memory[17];
            for(int i=0;i<4;i++){b.q[i]=memory[8+i];b.v[i]=memory[12+i];}
        }
        Engine engine{p,curve,planes,np,k0,k1,{p[31],p[32],p[33],p[34]}};
        for(j=0;j<rows;j++){
            Interval stat;
            for(int k=0;k<substeps;k++){
                double u[7],f=(k+.5)/substeps;
                for(int i=0;i<7;i++)u[i]=(1-f)*inputs[7*j+i]+f*inputs[7*j+i+7];
                engine.advance(b,u,duration/substeps,stat);
            }
            *out++=(j+1)*duration;
            for(const V&a:{b.q,b.v}){*out++=a[0];*out++=a[0]-a[1];*out++=a[2];*out++=a[3]-a[1];}
            for(double a:{stat.torque,stat.wave,stat.cell,stat.seal,stat.friction})*out++=a/duration;
            for(double a:{stat.torqueMax,stat.wmax,stat.vmax,stat.cammax,stat.work,stat.mingap})*out++=a;
            *out++=stat.contacts;*out++=b.seated;
            for(double a:stat.N)*out++=a/duration;
            for(double a:stat.M)*out++=a/duration;
            for(double a:stat.peak)*out++=a;
            for(double a:stat.pen)*out++=a*1.e3;
            *out++=stat.splits;*out++=stat.iterations;*out++=stat.transfer/duration;*out++=stat.maxTransfer;
            *out++=stat.pinNormal/duration;*out++=stat.pinElastic/duration;*out++=stat.pinFriction/duration;
            *out++=(stat.pinElastic+stat.pinFriction)/duration;
            *out++=p[35]>0. && curve[4].at(b.q[0],1)>0.?p[35]:0.;
            *out++=stat.pinPeak;
            *produced=j+1;
            // Open the fixture after both leading rims have cleared. No pose or speed reset.
            if(stop_on_exit && q[0]>0 && b.q[0]<=0. && b.q[1]<=0.)break;
        }
        // Commit state only after a complete and successful advance.
        for(int i=0;i<7;i++)memory[i]=b.tang[i];
        memory[7]=b.seated;
        for(int i=0;i<4;i++){memory[8+i]=b.q[i];memory[12+i]=b.v[i];}
        memory[16]=1.;memory[17]=b.tang[7];
        return 0;
    }catch(const exception&e){
        snprintf(err,512,"%s t=%.6f D=%.7f x=%.7f psi=%.7f y=%.7f",e.what(),j*duration,b.q[0],b.q[0]-b.q[1],b.q[2],b.q[3]-b.q[1]);return 1;
    }
}
