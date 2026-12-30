// Internal nut-to-body bearing. Units N, mm, radians. Projection against
// a shared hinge/slide has no independent lateral DOF. Twin diametrically
// opposite points on each face, each with its own stored shear displacement.
#include <cmath>
#include <algorithm>
extern "C" void predict(const double* pose,int n,const double* start,const double* history,
 double half,double mu,double collar,double* out){
    constexpr double kn=40000.,kt=.35*kn;
    double z=start[0],q=start[1],memory[4]{};
    std::copy_n(history,4,memory);
    for(int i=0;i<n;i++,pose+=31,out+=7){
        const auto next=pose[29],phi=pose[30];
        std::fill_n(out,7,0.);
        for(int j=0;j<4;j++){
            const double s=(j<2?-1.:1.);
            const double g=half-s*z,G=half-s*next;
            const double push=kn*std::max(0.,-G);
            out[0]+=push;
            const double prev=memory[j];
            if(g>0.){
                out[1]+=push;memory[j]=0.;out[6]+=push;
                continue;
            }
            const double travel=-s*collar*(phi-q),u=prev+travel;
            const bool slip=kt*std::abs(u)>mu*push;
            const double P=slip?kn*std::max(0.,mu*std::abs(u)-G)/(1.+mu*mu*kn/kt):push;
            const double shear=std::clamp(-kt*u,-mu*P,mu*P);
            out[1]+=P;
            out[2]+=-s*shear*collar*.001;
            memory[j]=-shear/kt;
            if(G>0.)out[3]+=P;
            out[4]+=slip&&P>0.?1.:0.;
            out[5]+=.001*(shear*travel+.5*kt*(memory[j]*memory[j]-prev*prev));
        }
        z=next;q=phi;
    }
}
