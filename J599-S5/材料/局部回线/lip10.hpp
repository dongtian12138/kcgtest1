#pragma once
#include <algorithm>
// One aperture. D and state in mm, force per MPa, slope in N/(mm MPa).
// Positive force opposes insertion. Restore one state double per aperture
// from replay files. Commit the new peak only when an integrator step settles.
namespace lip10 {
struct Response { double force, tangent, peak; };
struct Table {
    double start, end;
    int rows, cols;
    const double *load, *peak, *release, *deficit;
    Response at(const double *data, double x) const {
        if(x<start)return {0.,0.,0.};
        if(x>=end)return {data[cols-1],0.,0.};
        double h=(end-start)/(cols-1), t=(x-start)/h;
        int j=std::min(cols-2,int(t));
        double a=data[j],b=data[j+1];
        return {a+(b-a)*(t-j),(b-a)/h,0.};
    }
    Response trial(double D,double previous,double loading,double slope) const {
        if(D<=start)return {0.,0.,0.};
        double M=std::min(previous,end);
        if(D>=M)return {loading,slope,std::min(D,end)};
        int j=std::min(rows-2,int(std::upper_bound(peak,peak+rows,M)-peak)-1);
        double w=(M-peak[j])/(peak[j+1]-peak[j]);
        double R=(1.-w)*release[j]+w*release[j+1];
        for(int i=j;i<=j+1;i++){
            double f=i==j?1.-w:w;
            if(f==0.)continue;
            double x,k;
            if(D<R){
                k=(release[i]-start)/(R-start);
                x=start+k*(D-start);
            }else{
                k=(peak[i]-release[i])/(M-R);
                x=release[i]+k*(D-R);
            }
            auto d=at(deficit+i*cols,x);
            loading-=f*d.force;
            slope-=f*k*d.tangent;
        }
        return {loading,slope,M};
    }
    // Optional diagnostic integral, N mm / MPa. No cost in trial().
    // Evaluate at a cleared aperture before resetting the previous maximum.
    double integral(const double *v,double D) const {
        if(D<=start)return 0.;
        double h=(end-start)/(cols-1),q=(std::min(D,end)-start)/h;
        int j=std::min(cols-2,int(q));
        double t=q-j,sum=0.;
        for(int i=0;i<j;i++)sum+=.5*(v[i]+v[i+1]);
        sum+=t*(v[j]+.5*t*(v[j+1]-v[j]));
        return h*sum+std::max(0.,D-end)*v[cols-1];
    }
    double work(double D,double previous) const {
        double W=integral(load,D),M=std::min(previous,end);
        if(M<=start||D>=M)return W;
        D=std::max(start,D);
        int j=std::min(rows-2,int(std::upper_bound(peak,peak+rows,M)-peak)-1);
        double w=(M-peak[j])/(peak[j+1]-peak[j]);
        double r=(1.-w)*release[j]+w*release[j+1];
        for(int i=j;i<=j+1;i++){
            double f=i==j?1.-w:w;
            const double *v=deficit+i*cols;
            auto interval=[&](double p,double q,double a,double b){
                if(q<=p||D>=q||f==0.)return;
                if(b==a){ W+=f*(q-std::max(D,p))*at(v,a).force;return; }
                double x=a+(std::max(D,p)-p)*(b-a)/(q-p);
                W+=f*(integral(v,b)-integral(v,x))*(q-p)/(b-a);
            };
            interval(start,r,start,release[i]);
            interval(r,M,release[i],peak[i]);
        }
        return W;
    }
    Response trial(double D,double previous) const {
        auto a=at(load,D);
        return trial(D,previous,a.force,a.tangent);
    }
};
} // namespace lip10
