// J599 S5. Three independent generalized coordinates D, S, theta.
// Axis into the receptacle is positive. Clockwise from the cable end is positive.
// N, mm, N mm, rad, s, mJ. No axial kinematic drive or prescribed catch events.
// The BB/DD gauge, pin force tables and projected tangential spring law are
// descendants of the S3/S4 coaxial fixtures. No wave washer or auxiliary inertia.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <vector>
using namespace std;

namespace {
enum Param {
    pitch, helix, threadR, shoulder, play, camR, period, height, width, rounding,
    muThread, muFront, muBack, muShield, Gseal, Glip, atFront, fixedBody, frontR,
    phase, cells, hysteresis, kThread, kPad, kSeat, kRamp, gravity, hasSocket,
    zeta, shearRatio, kShield, massD, massS, spin, noTension, pairs, muPin,
    kPin, nominalPinMu, shieldCone, torqueCap, crestHalf, crownBlend, paramCount
};
enum Channel { threadCh, seatCh, frontCh, backCh, rampCh, emiCh, pinCh, channelCount };
constexpr double absent = 1.e5;
using V = array<double,3>;
using M = array<V,3>;
double sq(double x) { return x*x; }
double dot(const V& x,const V& y) { return x[0]*y[0]+x[1]*y[1]+x[2]*y[2]; }
void add(V& x,const V& y,double a) {
    for(int i=0;i<3;i++) x[i]+=a*y[i];
}
void outer(M& A,const V& x,const V& y,double a) {
    for(int i=0;i<3;i++) if(x[i]!=0.) add(A[i],y,x[i]*a);
}
V solve(M a,V b) {
    for(int j=0;j<3;j++) {
        int best=j;
        for(int i=j+1;i<3;i++) if(abs(a[i][j])>abs(a[best][j])) best=i;
        if(best!=j) { swap(a[j],a[best]); swap(b[j],b[best]); }
        if(abs(a[j][j])<1.e-25) throw runtime_error("singular tangent");
        for(int i=j+1;i<3;i++) {
            const double z=a[i][j]/a[j][j];
            for(int k=j+1;k<3;k++) a[i][k]-=z*a[j][k];
            b[i]-=z*b[j];
        }
    }
    for(int j=2;j>=0;j--) {
        for(int k=j+1;k<3;k++) b[j]-=a[j][k]*b[k];
        b[j]/=a[j][j];
    }
    return b;
}

struct Curve {
    const double *t;
    int rows,cols;
    struct Segment {
        const double *p;
        int n;
        double w,inv;
        double at(int col) const { return p ? p[col]+w*(p[n+col]-p[col]) : 0.; }
        double slope(int col) const { return p ? inv*(p[n+col]-p[col]) : 0.; }
    };
    Segment sample(double x) const {
        if(x<t[0]) return {};
        int a=0,b=rows-1;
        if(x>=t[b*cols]) return {t+b*cols,0,0.,0.};
        while(b-a>1) {
            int j=(a+b)/2;
            if(x>=t[j*cols]) a=j;
            else b=j;
        }
        const double *p=t+a*cols;
        const double inv=1./(p[cols]-p[0]);
        return {p,cols,(x-p[0])*inv,inv};
    }
};

// Each common radius yields a convex obstruction in unwrapped coordinates.
// Normalize each plane BEFORE computing the max, keeping the penalty potential
// continuous where the active support plane changes. The radial term for
// a working 60-degree flank is eliminated by the coaxial guide reaction.
struct Facet { double a,b,c; V n,t; };
struct Surface { double gap=absent; int id=-1; };
struct Thread {
    vector<Facet> face;
    double h,P;
    int k0,k1;
    Thread(const double *p,const double *planes,int count,int lo,int hi):
        h(p[helix]),P(p[pitch]),k0(lo),k1(hi) {
        const double r=p[threadR];
        for(int i=0;i<count;i++) {
            const double *w=planes+3*i;
            double nz=w[1], nt=w[0]*h/r;
            double nr=abs(abs(w[0])-sqrt(.5))<1.e-7 ? abs(nz)/sqrt(3.) : 0.;
            double inplane=hypot(nz,nt), norm=hypot(inplane,nr);
            face.push_back({w[0]/norm,w[1]/norm,w[2]/norm,
                            {0.,nz/norm,nt*r/norm},{0.,nt/inplane,-nz*r/inplane}});
        }
    }
    Surface at(double S,double angle) const {
        double p=h*angle;
        p-=P*floor(p/P);
        Surface best{};
        for(int j=k0;j<=k1;j++) {
            double d=-1.e30,x=p+j*P;
            int id=-1;
            for(int i=0;i<(int)face.size();i++) {
                const auto& f=face[i];
                double gap=f.a*x+f.b*S+f.c;
                if(gap>d) { d=gap; id=i; }
                if(d>=best.gap) break;
            }
            if(d<best.gap) best={d,id};
        }
        return best;
    }
};

// Separate compliant unilateral pads. A ramp extends under the plane by
// continuing its signed profile. At its foot both springs can share a load.
// Abruptly enabling a pre-compressed spring at |u|=w would create energy.
// Adjacent halves of ONE lobe instead share ONE potential and shear history.
struct Profile {
    double H,w,e,P,offset,R,cap,blend,slope,f;
    Profile(const double *p):H(p[height]),w(p[width]),e(p[rounding]),P(p[period]),
        offset(p[phase]),R(p[camR]),cap(p[crestHalf]),blend(p[crownBlend]),slope(H/(w-cap-blend*.5)),f(1./hypot(1.,slope/R)) {}
    double local(double theta) const {
        double a=theta+offset;
        return a-P*floor(a/P+.5);
    }
    struct Lift { double value,slope; int zone; };
    Lift at(double u) const {
        if(cap>0. && abs(u)<=cap) return {H,0.,2};
        double a=abs(u)-cap, d=w-cap-a, sign=copysign(1.,u);
        double v=d, dv=1.;
        // The effective crown blend is twice the blend of one mating face.
        // At the optional toe, continue below the race with a bounded slope.
        if(a<blend) { v=w-cap-.5*(a*a/blend+blend); dv=a/blend; }
        else if(e>0. && d<e) {
            if(d<=-3*e) { v=d+2*e; dv=1.; }
            else { v=(d+e)*abs(d+e)/(4*e); dv=abs(d+e)/(2*e); }
        }
        int zone=a+cap>=w+e ? 0 : u<0. ? -1 : 1;
        return {slope*v,-sign*slope*dv,zone};
    }
    double chord(double u,double d) const {
        // Integrate the piecewise-linear derivative directly. Differencing two
        // almost equal heights near stiction can corrupt the Newton residual.
        if(d==0.) return at(u).slope;
        const double v=u+d;
        const double a=abs(u),b=abs(v),lo=min(a,b),hi=max(a,b);
        const double factor=u*v<0. ? copysign(1.,v)*(2*u+d)/d : copysign(1.,u==0.?v:u);
        if(hi==lo) return factor*at(lo).slope;
        if(hi<=cap) return 0.;
        if(lo>=cap+blend && hi<=w-e) return -slope*factor;
        // Average normalized derivative on every subinterval traversed by
        // |theta|. Do not divide by d again after accounting for the sign.
        double sum=0.;
        auto part=[&](double x,double y,double level,double grad) {
            double l=max(x,lo),r=min(y,hi);
            if(l<r) sum+=(r-l)*(level+grad*((l-x)+(r-x))*.5);
        };
        if(blend>0.) part(cap,cap+blend,0.,1./blend);
        part(cap+blend,w-e,1.,0.);
        if(e>0.) {
            part(w-e,w+e,1.,-.5/e);
            part(w+e,w+3*e,0.,.5/e);
        }
        part(w+3*e,hi,1.,0.);
        return -slope*factor*sum/(hi-lo);
    }
};

struct Body {
    V q{},v{};
    double stretch[channelCount]{};
    bool seated=false;
    int previousFace=-1;
};

struct Contact {
    V n{},t{};
    double g=absent, kn=0.,kt=0.,mu=0.,prior=0.,old=0.,N=0.,T=0.,bn=0.,en=0.;
    double margin=0.;
    // n=dg/dq, t maps the same generalized velocity to signed sliding speed.
    void normal(double gap,const V& jn,const V& jt,double coeff,double k,double shear,
                double memory,const V& invMass,double dt,double ratio) {
        g=gap; n=jn; t=jt; mu=coeff; kn=k; kt=k*shear; old=prior=memory;
        double inv=sq(n[0])*invMass[0]+sq(n[1])*invMass[1]+sq(n[2])*invMass[2];
        // A fixed core cannot penetrate the seat in a gauge-only test.
        double c=inv>0. ? 2.*ratio*sqrt(k/inv) : 0.;
        // Damping starts only after touching, with no tensile normal force.
        bn=-kn*g-c*max(g,0.)/dt;
        en=kn*dt+c;
    }
    void apply(V& r,M& J,const V& v,double dt) {
        N=max(0.,bn-en*dot(n,v));
        T=margin=0.;
        if(N<=0.) return;
        add(r,n,-N);
        outer(J,n,n,en);
        if(mu==0. || kt==0.) return;
        double trial=-kt*(old+dt*dot(t,v));
        T=clamp(trial,-mu*N,mu*N);
        if(T==trial) outer(J,t,t,kt*dt);
        else outer(J,t,n,copysign(mu,T)*en);
        add(r,t,-T);
        margin=mu*N-abs(T);
    }
    // Axial shear contacts. Their reaction limits need not be symmetric on
    // the curved pin nose. Positive displacement means pushing the core in.
    void axial(V& r,M& J,const V& v,double dt,double inward,double outward,
               double di,double dout) {
        double trial=-kt*(old+dt*v[0]);
        T=clamp(trial,-inward,outward);
        r[0]-=T;
        if(trial < -inward) J[0][0]+=di*dt;
        else if(trial > outward) J[0][0]-=dout*dt;
        else J[0][0]+=kt*dt;
        margin=min(inward+T,outward-T);
    }
    double stretch() const { return kt>0. ? -T/kt : 0.; }
    double force(int i) const { return n[i]*N+t[i]*T; }
    double energy(double gap,double displacement) const {
        return .5*(kn*sq(min(0.,gap))+kt*sq(displacement));
    }
};

struct Step {
    const double *p;
    const Curve *curve;
    const Profile& profile;
    const Body& b;
    const Thread& mesh;
    Contact c[channelCount]{};
    V rhs{},diag{};
    double dt,u0,drive0,driveDamping;
    Profile::Lift h0{};
    double seal=0.,lip=0.,press=0.,shield=0.,pinNorm=0.,pinElastic=0.;
    double support=0.,forceError=0.,torqueError=0.;
    int iterations=0;
    bool camActive=false;

    Step(const double *params,const Curve *table,const Profile& shape,const Body& old,
         const Thread& bb,Surface s,const double *u,double dt_):
         p(params),curve(table),profile(shape),b(old),mesh(bb),dt(dt_) {
        const double x=b.q[0]-b.q[1];
        u0=profile.local(b.q[2]);
        h0=profile.at(u0);
        const V inv{p[fixedBody] ? 0. : 1./p[massD],1./p[massS],1./p[spin]};
        drive0=u[2]+u[3]*(u[4]-b.q[2]);
        driveDamping=u[3]*dt+u[5];
        rhs={u[0],u[1],drive0};
        for(int i=0;i<3;i++) {
            diag[i]=p[massD+i]/dt;
            rhs[i]+=diag[i]*b.v[i];
            if(i!=2) rhs[i]+=p[massD+i]*p[gravity];
        }
        diag[2]+=driveDamping;
        diag[1]+=u[6];
        auto set=[&](int i,double g,const V& n,const V& t,double mu,double k) {
            c[i].normal(g,n,t,mu,k,p[shearRatio],b.stretch[i],inv,dt,p[zeta]);
        };
        if(p[hasSocket]) {
            const auto& row=mesh.face[s.id];
            set(threadCh,s.gap,row.n,row.t,p[muThread],p[kThread]);
            // Project the previous tangential displacement at a change of face.
            // Losing the orthogonal component can only dissipate energy.
            if(b.previousFace>=0 && b.previousFace!=s.id) {
                const auto& t=mesh.face[b.previousFace].t;
                c[threadCh].old*=clamp(t[1]*row.t[1]+t[2]*row.t[2]/sq(p[threadR]),-1.,1.);
            }
            set(seatCh,p[shoulder]-b.q[0],{-1,0,0},{},0.,p[kSeat]);
            c[emiCh].t=c[pinCh].t={1.,0.,0.};
            c[emiCh].kt=p[kShield];
            c[pinCh].kt=p[kPin]*p[pairs];
            for(int i:{emiCh,pinCh}) c[i].old=c[i].prior=b.stretch[i];
        }
        set(frontCh,x,{1,-1,0},{0,0,p[frontR]},p[muFront],p[kPad]);
        set(backCh,p[play]-x,{-1,1,0},{0,0,p[camR]},p[muBack],p[kPad]);
        if(p[height]>0.) {
            const double sign=p[atFront] ? 1. : -1.;
            const double f=profile.f,s=h0.slope,r=profile.R;
            const double g=p[atFront] ? x : p[play]-x;
            // f is CONSTANT for the whole potential, including rounded controls.
            // This is a fixed compliance in the nominal flank-normal coordinate.
            set(rampCh,f*(g-h0.value),{sign*f,-sign*f,-f*s},
                {sign*f*s/r,-sign*f*s/r,f*r},p[muBack],p[kRamp]);
            camActive=true;
        }
    }

    void materials(double D,const V& v,V& r,M& J) {
        const auto band=curve[0].sample(D);
        const auto mouths=curve[1].sample(D);
        const int col=b.seated && p[hysteresis] ? 3 : 1;
        seal=band.at(1)*p[Gseal];
        lip=mouths.at(col)*p[Glip]*p[cells];
        double k=band.slope(1)*p[Gseal];
        if(lip<0. && p[noTension]) lip=0.;
        else k+=mouths.slope(col)*p[Glip]*p[cells];
        const auto emi=curve[2].sample(D);
        shield=p[muShield]*emi.at(2);
        double d=p[muShield]*emi.slope(2);
        press=emi.at(3);
        k+=emi.slope(3);
        if(p[shieldCone] && emi.at(2)>0.) {
            // Equivalent moving contact slope a=press/Fr. Relate Coulomb
            // traction to the actual radial reaction on the inclined contact.
            // The conservative ramp component (press) is counted only once.
            const double F=emi.at(2), dF=emi.slope(2);
            const double mu=p[muShield], dg=emi.slope(3);
            const double m=mu*(F*F+press*press), dm=2*mu*(F*dF+press*dg);
            const double lo=F-mu*press, hi=F+mu*press;
            c[emiCh].axial(r,J,v,dt,m/lo,m/hi,(dm-m/lo*(dF-mu*dg))/lo,
                           (dm-m/hi*(dF+mu*dg))/hi);
        } else c[emiCh].axial(r,J,v,dt,shield,shield,d,d);
        if(p[pairs]>0.) {
            const auto pin=curve[3].sample(D);
            double count=p[pairs];
            pinNorm=count*pin.at(1);
            pinElastic=count*pin.at(2);
            k+=count*pin.slope(2);
            if(p[muPin]==p[nominalPinMu]) {
                // Preserve the independently integrated nose contacts.
                c[pinCh].axial(r,J,v,dt,count*pin.at(5),count*pin.at(6),
                               count*pin.slope(5),count*pin.slope(6));
            } else {
                // Off-table friction sensitivity uses the average contact slope.
                double a=pin.at(4), da=pin.slope(4), m=p[muPin];
                double f=pinNorm*m*(1.+a*a);
                double df=m*(count*pin.slope(1)*(1.+a*a)+2*pinNorm*a*da);
                double lo=1.-m*a, hi=1.+m*a;
                c[pinCh].axial(r,J,v,dt,f/lo,f/hi,(df+f*m*da/lo)/lo,(df-f*m*da/hi)/hi);
            }
        }
        r[0]+=lip+seal+press+pinElastic;
        J[0][0]+=dt*k;
    }

    double eval(const V& v,V& r,M& J) {
        J={};
        for(int i=0;i<3;i++) {
            r[i]=diag[i]*v[i]-rhs[i];
            J[i][i]=diag[i];
        }
        if(p[torqueCap]>=0. && drive0-driveDamping*v[2]>p[torqueCap]) {
            r[2]+=drive0-driveDamping*v[2]-p[torqueCap];
            J[2][2]-=driveDamping;
        }
        if(p[hasSocket]) materials(b.q[0]+v[0]*dt,v,r,J);
        if(camActive) {
            const double d=v[2]*dt;
            // Discrete gradient, valid even on a substep crossing the crest.
            const double s=profile.chord(u0,d);
            auto& z=c[rampCh];
            z.n[2]=-profile.f*s;
            z.t[0]=z.n[0]*s/profile.R;
            z.t[1]=-z.t[0];
        }
        for(int i=0;i<=rampCh;i++) c[i].apply(r,J,v,dt);
        if(p[fixedBody]) {
            support=r[0];
            r[0]=v[0]*diag[0];
            J[0]={diag[0],0.,0.};
        }
        forceError=max(abs(r[0]),abs(r[1]));
        torqueError=abs(r[2]);
        return max(forceError,.05*torqueError);
    }

    bool iterate(V& v) {
        V r{};
        M J{};
        double err=eval(v,r,J);
        for(iterations=1;iterations<=24;iterations++) {
            if(err<2.e-9) return true;
            V change=solve(J,r);
            V test=v;
            add(test,change,-1.);
            double next=eval(test,r,J);
            if(next>=err) {
                for(double a=.5;a>=.015625;a*=.5) {
                    V tmp=v;
                    add(tmp,change,-a);
                    double at=eval(tmp,r,J);
                    if(at<next) { next=at; test=tmp; }
                    if(next<.7*err) break;
                }
                next=eval(test,r,J);
            }
            v=test;
            err=next;
        }
        return false;
    }
};

struct Stats {
    double N[5]{},moment[5]{},peak[5]{},pen[5]{},maxMoment[5]{};
    double drive=0.,lip=0.,seal=0.,shield=0.,press=0.,drag=0.;
    double peakDrive=0.,maxSpin=0.,maxD=0.,maxS=0.,work=0.,minGap=absent;
    int nContacts=0, splits=0, iterations=0, depth=0;
    double support=0.,pinNormal=0.,pinElastic=0.,pinFriction=0.,peakPin=0.;
    double axialBack=0.,axialFront=0.,maxF=0.,maxT=0.;
    double contactWork=0.,contactU=0.,loss=0.,injected=0.;
    double normalLoss=0.,shearLoss=0.,normalInjected=0.,shearInjected=0.;
    double rearWork=0.,rearU=0.,rearLoss=0.,rearInjected=0.;
    double kinetic=0.,inertialLoss=0.,weight=0.,tableWork=0.,error=0.;
    double minLip=absent,maxLip=-absent,minSeat=absent,minThread=absent;
    double netSleeve=0.,frictionMargin=0.,tauRamp=0.,tauRampMu=0.,tauPad=0.;
};

struct Engine {
    const double *p;
    const Curve *curve;
    const Profile& profile;
    const Thread& mesh;
    Surface surface;

    void advance(Body& b,const double *u,double dt,Stats& a,double *raw,int level=0) {
        Step step(p,curve,profile,b,mesh,surface,u,dt);
        V v=b.v;
        bool ok=step.iterate(v);
        V q=b.q;
        add(q,v,dt);
        auto end=profile.at(profile.local(q[2]));
        bool edge=end.zone!=step.h0.zone;
        Surface next=p[hasSocket] ? mesh.at(q[1],q[2]) : Surface{};
        bool faceEdge=next.id!=surface.id && min(next.gap,surface.gap)<0.;
        if(level<14 && (!ok || (level<6 && ((edge && p[height]>0.) || faceEdge))
                        || abs(v[2])*dt>.05*p[width])) {
            ++a.splits;
            advance(b,u,.5*dt,a,raw,level+1);
            advance(b,u,.5*dt,a,raw,level+1);
            return;
        }
        if(!ok || !isfinite(q[0]+q[1]+q[2])) throw runtime_error("no equilibrium");
        if(next.gap<-.08) throw runtime_error("thread compliance outside local contact model");
        auto& c=step.c;
        const int side=p[atFront] ? frontCh : backCh;
        const double force=u[1]-u[6]*v[1];
        double torque=u[2]+u[3]*(u[4]-q[2])-u[5]*v[2];
        if(p[torqueCap]>=0.) torque=min(torque,p[torqueCap]);
        const double applied=dt*(u[0]*v[0]+force*v[1]+torque*v[2]);
        const double gravityWork=dt*p[gravity]*(p[massD]*v[0]+p[massS]*v[1]);
        const double table=-dt*v[0]*(step.lip+step.seal+step.press+step.pinElastic);
        const double x=q[0]-q[1];
        double after[channelCount]{
            next.gap,p[hasSocket]?p[shoulder]-q[0]:absent,x,p[play]-x,
            step.camActive ? profile.f*((p[atFront]?x:p[play]-x)-end.value) : absent,absent,absent
        };
        // Here n and t use the same fixed scaling in the virtual displacement
        // coordinates. Report the physical normal magnitude even on a plateau,
        // a fillet or a substep straddling the apex.
        const double camScale=hypot(c[rampCh].n[0],c[rampCh].n[2]/p[camR]);
        const double camN=c[rampCh].N*camScale;
        double contactWork=0.;
        a.contactU=a.rearU=0.;
        for(int i=0;i<channelCount;i++) {
            auto& row=c[i];
            double w=dt*(row.N*dot(row.n,v)+row.T*dot(row.t,v));
            double stored=row.energy(after[i],row.stretch());
            double loss=row.energy(row.g,row.prior)-stored-w;
            // Audit the two work channels independently, so friction cannot
            // mask a spurious release of normal energy or vice versa.
            double normalLoss=.5*row.kn*(sq(min(0.,row.g))-sq(min(0.,after[i])))
                              -dt*row.N*dot(row.n,v);
            double shearLoss=.5*row.kt*(sq(row.prior)-sq(row.stretch()))
                             -dt*row.T*dot(row.t,v);
            a.normalLoss+=normalLoss;
            a.shearLoss+=shearLoss;
            a.normalInjected=max(a.normalInjected,-normalLoss);
            a.shearInjected=max(a.shearInjected,-shearLoss);
            contactWork+=w;
            a.contactU+=stored;
            a.loss+=loss;
            a.injected=max(a.injected,-loss);
            a.frictionMargin=min(a.frictionMargin,row.margin);
            if(i==backCh || (i==rampCh && side==backCh)) {
                a.rearWork+=w;
                a.rearU+=stored;
                a.rearLoss+=loss;
                a.rearInjected=max(a.rearInjected,-loss);
            }
            if(i<=rampCh) {
                double load=i==rampCh?camN:row.N, moment=row.force(2);
                if(i==side) { load+=camN; moment+=c[rampCh].force(2); }
                a.N[i]+=dt*load;
                a.moment[i]+=dt*moment;
                a.peak[i]=max(a.peak[i],load);
                a.pen[i]=max(a.pen[i],-after[i]);
                a.maxMoment[i]=max(a.maxMoment[i],abs(moment));
            }
            b.stretch[i]=row.stretch();
        }

        double oldK=0.,newK=0.,backward=0.;
        for(int i=0;i<3;i++) {
            const double m=.5*p[massD+i];
            oldK+=m*sq(b.v[i]);
            newK+=m*sq(v[i]);
            backward+=m*sq(v[i]-b.v[i]);
        }
        // Signed work of the material tables is recorded separately from
        // contact storage. We do not assert a thermodynamic model for the rubber.
        a.kinetic=newK;
        a.inertialLoss+=backward;
        a.contactWork+=contactWork;
        a.weight+=gravityWork;
        a.tableWork+=table;
        a.work+=applied;
        a.error+=abs(newK-oldK+backward-applied-gravityWork-table-contactWork);
        a.maxF=max(a.maxF,step.forceError);
        a.maxT=max(a.maxT,step.torqueError);
        a.maxSpin=max(a.maxSpin,abs(v[2]));
        a.maxD=max(a.maxD,abs(v[0]));
        a.maxS=max(a.maxS,abs(v[1]));
        a.minGap=min(a.minGap,next.gap);
        a.nContacts+=c[threadCh].N>0.;
        a.depth=max(a.depth,level);
        a.iterations=max(a.iterations,step.iterations);
        a.support+=dt*step.support;
        a.drive+=dt*torque;
        a.lip+=dt*step.lip;
        a.seal+=dt*step.seal;
        a.shield+=dt*step.shield;
        a.press+=dt*step.press;
        a.drag-=dt*c[emiCh].T;
        a.pinNormal+=dt*step.pinNorm;
        a.pinElastic+=dt*step.pinElastic;
        a.pinFriction-=dt*c[pinCh].T;
        a.peakPin=max(a.peakPin,abs(step.pinElastic-c[pinCh].T));
        a.peakDrive=max(a.peakDrive,abs(torque));
        a.minLip=min(a.minLip,step.lip);
        a.maxLip=max(a.maxLip,step.lip);
        a.minSeat=min(a.minSeat,c[seatCh].N);
        a.minThread=min(a.minThread,c[threadCh].N);
        a.netSleeve=max(a.netSleeve,abs(force));
        double backAxial=-c[backCh].force(0)-(side==backCh?c[rampCh].force(0):0.);
        double frontAxial=c[frontCh].force(0)+(side==frontCh?c[rampCh].force(0):0.);
        a.axialBack+=dt*backAxial;
        a.axialFront+=dt*frontAxial;
        a.tauRamp+=dt*c[rampCh].n[2]*c[rampCh].N;
        a.tauRampMu+=dt*c[rampCh].t[2]*c[rampCh].T;
        a.tauPad+=dt*c[backCh].force(2);
        if(raw) {
            double record[]{v[2],q[2],torque,q[0],q[1],c[threadCh].N,c[seatCh].N,
                c[frontCh].N+(side==frontCh?camN:0.),
                c[backCh].N+(side==backCh?camN:0.),camN,
                c[backCh].force(2)+(side==backCh?c[rampCh].force(2):0.),
                step.lip,c[threadCh].force(2),backAxial};
            copy(begin(record),std::end(record),raw);
        }
        if(p[hasSocket] && q[0]>=p[shoulder]) b.seated=true;
        if(q[0]<curve[1].t[0]) b.seated=false;
        b.previousFace=surface.id;
        surface=next;
        b.q=q;
        b.v=v;
    }
};
}

extern "C" int run_rig(const double *p,int npar,const double *planes,int np,int k0,int k1,
    const int *dims,const double *ring,const double *lip,const double *emi,const double *pin,
    const double *inputs,int rows,int substeps,double duration,const double *q,const double *v,
    double *out,int nc,double *raw,int nr,char *err,int stopOnExit,int *produced,double *memory,int nm) {
    Body b{};
    int j=0;
    try {
        if(npar!=paramCount || nc!=89 || nr!=14 || nm!=16 || rows<1 || substeps<1 || duration<=0.)
            throw runtime_error("C++ / Python interface mismatch");
        const Curve curve[]{{ring,dims[0],dims[1]},{lip,dims[2],dims[3]},
                            {emi,dims[4],dims[5]},{pin,dims[6],dims[7]}};
        const Profile shape(p);
        const Thread bb(p,planes,np,k0,k1);
        auto coords=[](const double *x)->V{return {x[0],x[0]-x[1],x[2]};};
        b.q=coords(q);
        b.v=coords(v);
        if(memory[15]!=0.) {
            for(int i=0;i<channelCount;i++) b.stretch[i]=memory[i];
            b.seated=memory[7]!=0.;
            for(int i=0;i<3;i++) { b.q[i]=memory[8+i]; b.v[i]=memory[11+i]; }
            b.previousFace=(int)memory[14];
            if(b.previousFace < -1 || b.previousFace>=np) throw runtime_error("bad facet state");
        }
        Engine engine{p,curve,shape,bb,p[hasSocket]?bb.at(b.q[1],b.q[2]):Surface{}};
        for(j=0;j<rows;j++) {
            Stats a;
            for(int k=0;k<substeps;k++) {
                double u[7];
                double f=(k+.5)/substeps;
                for(int i=0;i<7;i++) u[i]=(1.-f)*inputs[7*j+i]+f*inputs[7*j+i+7];
                engine.advance(b,u,duration/substeps,a,raw);
                if(raw) raw+=nr;
            }
            const double scale=1./duration;
            double *base=out;
            *out++=(j+1)*duration;
            for(const V& x:{b.q,b.v}) { *out++=x[0]; *out++=x[0]-x[1]; *out++=x[2]; }
            *out++=b.q[1];
            *out++=b.v[1];
            *out++=max(0.,shape.at(shape.local(b.q[2])).value);
            for(double x:{a.drive,a.lip,a.seal,a.shield,a.press,a.drag}) *out++=x*scale;
            for(double x:{a.peakDrive,a.maxSpin,a.maxD,a.maxS,a.work,a.minGap}) *out++=x;
            *out++=a.nContacts;
            *out++=b.seated;
            for(double x:a.N) *out++=x*scale;
            for(double x:a.moment) *out++=x*scale;
            for(double x:a.peak) *out++=x;
            for(double x:a.pen) *out++=x*1000.;
            for(double x:a.maxMoment) *out++=x;
            *out++=a.splits;
            *out++=a.iterations;
            for(double x:{a.support,a.pinNormal,a.pinElastic,a.pinFriction,a.pinElastic+a.pinFriction})
                *out++=x*scale;
            *out++=p[hasSocket] && curve[3].sample(b.q[0]).at(1)>0. ? p[pairs] : 0.;
            *out++=a.peakPin;
            *out++=a.axialBack*scale;
            *out++=a.axialFront*scale;
            for(double x:{a.maxF,a.maxT,a.contactWork,a.contactU,a.loss,a.injected,
                          a.rearU,a.rearWork,a.rearLoss,a.rearInjected,
                          a.kinetic,a.inertialLoss,a.weight,a.tableWork,a.error,
                          a.minLip,a.maxLip,a.minSeat,a.minThread,a.netSleeve,a.frictionMargin}) *out++=x;
            *out++=a.depth;
            for(double x:{a.tauRamp,a.tauRampMu,a.tauPad}) *out++=x*scale;
            for(double x:{a.normalLoss,a.shearLoss,a.normalInjected,a.shearInjected}) *out++=x;
            if(out-base!=nc) throw runtime_error("column count");
            *produced=j+1;
            if(stopOnExit && p[hasSocket] && q[0]>0. && b.q[0]<=0. && b.q[1]<=0.) break;
        }
        for(int i=0;i<channelCount;i++) memory[i]=b.stretch[i];
        memory[7]=b.seated;
        for(int i=0;i<3;i++) { memory[8+i]=b.q[i]; memory[11+i]=b.v[i]; }
        memory[14]=b.previousFace;
        memory[15]=1.;
        return 0;
    } catch(const exception& e) {
        snprintf(err,512,"%s t=%.9f D=%.9f x=%.9f theta=%.9f",
            e.what(),j*duration,b.q[0],b.q[0]-b.q[1],b.q[2]);
        return 1;
    }
}
