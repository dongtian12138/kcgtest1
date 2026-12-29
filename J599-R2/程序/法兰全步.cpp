// Exhaustive retrospective support of the hand links on the proximal flange plane.
// Exact extremum on a convex polytope via a warm-started vertex walk.
// No controller, forward dynamics, or forces. Inputs are original pose records.
#include <mujoco/mujoco.h>
#include <array>
#include <vector>
#include <cmath>
#include <algorithm>
#include <cstdio>
#include <stdexcept>
using namespace std;
namespace {
struct Hull{
    const double* xyz=nullptr;int id=0;vector<vector<int>> adj;
    inline double value(int i,const double*v) const{
        const auto q=xyz+3*i;return q[0]*v[0]+q[1]*v[1]+q[2]*v[2];
    }
    double support(const double*v,bool check){
        double s=value(id,v);
        for(int k=0;k<int(adj.size());k++){
            int old=id;
            for(int j:adj[old]){double z=value(j,v);if(z<s){id=j;s=z;}}
            if(old==id)break;
        }
        if(check)for(int j=0;j<int(adj.size());j++)if(value(j,v)<s-1.e-8)throw runtime_error("support cross-check");
        return s;
    }
};
}
extern "C" int clearance(mjModel*m,mjData*d,const double*rows,int nr,const double*socket,
 const double*pts,const int*faces,const int*counts,double station,double*result){
 try{
    if(m->nq!=24)return 2;
    Hull hull[9];
    for(int i=0;i<9;i++){
        int nv=*counts++,nf=*counts++;
        hull[i].xyz=pts;pts+=3*nv;hull[i].adj.resize(nv);
        for(int f=0;f<nf;f++,faces+=3)for(int k=0;k<3;k++){
            int a=faces[k],b=faces[(k+1)%3];
            if(a<0||a>=nv||b<0||b>=nv)throw runtime_error("hull index");
            hull[i].adj[a].push_back(b);hull[i].adj[b].push_back(a);
        }
        for(auto&v:hull[i].adj){sort(v.begin(),v.end());v.erase(unique(v.begin(),v.end()),v.end());if(v.empty())throw runtime_error("unused vertex");}
        result[2*i]=1e12;result[2*i+1]=-1.;
    }
    const double n[3]={socket[2],socket[6],socket[10]};
    const double z0=n[0]*socket[3]+n[1]*socket[7]+n[2]*socket[11];
    for(int k=0;k<nr;k++){
        mju_copy(d->qpos,rows+k*25+1,24);mj_kinematics(m,d);
        for(int i=0;i<9;i++){
            int h=i+9;double u[3];mju_mulMatTVec3(u,d->xmat+9*h,n);
            double gap=mju_dot3(n,d->xpos+3*h)-z0+station+hull[i].support(u,k%8192==0);
            if(!isfinite(gap))throw runtime_error("NaN");
            if(gap<result[2*i]){result[2*i]=gap;result[2*i+1]=k;}
        }
    }
    return 0;
 }catch(const exception&e){fprintf(stderr,"%s\n",e.what());return 1;}
}
