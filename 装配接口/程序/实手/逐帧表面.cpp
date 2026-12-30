// Offline triangle distance certificate. Uses no MuJoCo contact or dynamics
// solver. The recorded simulation state supplies only forward kinematics.
#include <mujoco/mujoco.h>
#include <algorithm>
#include <array>
#include <vector>
#include <numeric>
#include <cmath>
#include <stdexcept>
#include <limits>
#include <cstddef>
namespace witness {
using V=std::array<double,3>;
inline V plus(V x,V y){return {x[0]+y[0],x[1]+y[1],x[2]+y[2]};}
inline V sub(V x,V y){return {x[0]-y[0],x[1]-y[1],x[2]-y[2]};}
inline V mul(V x,double a){return {x[0]*a,x[1]*a,x[2]*a};}
inline double dot(V x,V y){return x[0]*y[0]+x[1]*y[1]+x[2]*y[2];}
inline V cross(V a,V b){return {a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]};}
inline double len(V x){return dot(x,x);}
inline V load(const double* p){return {p[0],p[1],p[2]};}
inline double clip(double x){return std::clamp(x,0.,1.);}
using Face=std::array<V,3>;
struct Rigid {
    V c;std::array<double,9> R;
    V operator()(V x)const{
        return plus(c,{R[0]*x[0]+R[1]*x[1]+R[2]*x[2],
                       R[3]*x[0]+R[4]*x[1]+R[5]*x[2],
                       R[6]*x[0]+R[7]*x[1]+R[8]*x[2]});
    }
    V inverse(V x)const{
        V q=sub(x,c);V y;
        mju_mulMatTVec3(y.data(),R.data(),q.data());
        return y;
    }
    V half(V e)const{
        return {std::abs(R[0])*e[0]+std::abs(R[1])*e[1]+std::abs(R[2])*e[2],
                std::abs(R[3])*e[0]+std::abs(R[4])*e[1]+std::abs(R[5])*e[2],
                std::abs(R[6])*e[0]+std::abs(R[7])*e[1]+std::abs(R[8])*e[2]};
    }
    void relative(const mjData*d,int u,int v){
        const auto* b=d->xmat+9*v;
        V p=sub(load(d->xpos+3*u),load(d->xpos+3*v));
        mju_mulMatTVec3(c.data(),b,p.data());mju_mulMatTMat(R.data(),b,d->xmat+9*u,3,3,3);
    }
};
struct Box{
    V c,h;int begin,end,left=-1,right=-1;
};
struct Mesh{
    int body=0;
    std::vector<V> vertices;
    std::vector<std::array<int,3>> faces;
    std::vector<int> order;
    std::vector<Box> nodes;
    int group(int lo,int hi,const std::vector<V>&centres){
        int at=nodes.size();nodes.emplace_back();
        V mn{1.e10,1.e10,1.e10},mx{-1.e10,-1.e10,-1.e10};
        for(int k=lo;k<hi;k++)for(int j:faces[order[k]]){
            const V& v=vertices[j];for(int i=0;i<3;i++){mn[i]=std::min(mn[i],v[i]);mx[i]=std::max(mx[i],v[i]);}
        }
        V h=mul(sub(mx,mn),.5);
        Box q{mul(plus(mx,mn),.5),h,lo,hi};
        if(hi-lo>5){
            int axis=(h[1]>h[0])?1:0;if(h[2]>h[axis])axis=2;
            int mid=(lo+hi)/2;
            std::nth_element(order.begin()+lo,order.begin()+mid,order.begin()+hi,
                [&](int a,int b){return centres[a][axis]<centres[b][axis];});
            q.left=group(lo,mid,centres);q.right=group(mid,hi,centres);
        }
        nodes[at]=q;return at;
    }
    void init(int b,const double* v,int n,const int* f,int t){
        if(t<=0||n<3||!nodes.empty())throw std::runtime_error("invalid mesh");
        body=b;vertices.reserve(n);faces.reserve(t);std::vector<V> centres(t);
        for(int i=0;i<n;i++)vertices.push_back(load(v+3*i));
        for(int i=0;i<t;i++){
            int a=f[3*i],j=f[3*i+1],k=f[3*i+2];
            if(std::min(a,std::min(j,k))<0||std::max(a,std::max(j,k))>=n)throw std::runtime_error("out-of-bounds");
            faces.push_back({a,j,k});centres[i]=plus(vertices[a],plus(vertices[j],vertices[k]));
        }
        order.resize(t);std::iota(order.begin(),order.end(),0);
        nodes.reserve(std::size_t(t)*5/6+2);group(0,t,centres);
    }
    Face triangle(int k)const{
        auto f=faces[k];return {vertices[f[0]],vertices[f[1]],vertices[f[2]]};
    }
};
struct MinPair{
    double d2=1.e20;V x{},y{};int which=-1;int fa=-1,fb=-1;
    void lower(V a,V b,bool reverse=false){
        double q=len(sub(a,b));
        if(q<d2){d2=q;x=reverse?b:a;y=reverse?a:b;}
    }
    // End-point to edge including degenerate edges.
    void point(V a,V b,V p,bool reverse){
        V t=sub(b,a);double w=len(t);
        lower(plus(a,mul(t,w>0.?clip(dot(t,sub(p,a))/w):0.)),p,reverse);
    }
    void edges(V a,V b,V c,V d){
        V e=sub(b,a),f=sub(d,c),n=cross(e,f),g=sub(c,a);double den=len(n);
        if(den>1.e-32){
            double u=dot(cross(g,f),n)/den,w=dot(cross(g,e),n)/den;
            if(u>=0.&&u<=1.&&w>=0.&&w<=1.)lower(plus(a,mul(e,u)),plus(c,mul(f,w)));
        }
        point(a,b,c,false);point(c,d,a,true);
    }
    // Vertex or edge piercing a face, evaluated with barycentric
    // coordinates. Reconstruct the projected point on that face before
    // measuring the gap, even for a purported intersection.
    void project(const Face&a,const Face&b,bool reverse){
        V e=sub(b[1],b[0]),f=sub(b[2],b[0]);V N=cross(e,f);double nn=len(N);
        if(!(nn>1.e-28))return;
        auto check=[&](V p){
            V h=sub(p,b[0]);
            double u=dot(cross(h,f),N)/nn,w=dot(cross(e,h),N)/nn;
            if(u>=0.&&w>=0.&&u+w<=1.)lower(p,plus(b[0],plus(mul(e,u),mul(f,w))),reverse);
        };
        for(int i=0;i<3;i++){
            V p=a[i],q=a[(i+1)%3];
            double s=dot(N,sub(p,b[0])),t=dot(N,sub(q,b[0]));
            check(p);if(s*t<0.)check(plus(p,mul(sub(q,p),clip(s/(s-t)))));
        }
    }
    void triangles(const Face& a,const Face& b){
        project(a,b,false);project(b,a,true);
        for(int i=0;i<3;i++)for(int j=0;j<3;j++)edges(a[i],a[(i+1)%3],b[j],b[(j+1)%3]);
    }
};
struct Search{
    const Mesh &a,&b;
    Rigid T;
    MinPair &best;
    int target;
    double enough;
    double lower(int i,int j)const{
        const auto &x=a.nodes[i],&y=b.nodes[j];
        V t=sub(T(x.c),y.c),h=plus(T.half(x.h),y.h);
        double val=0.;
        for(int k=0;k<3;k++){
            double p=std::max(0.,std::abs(t[k])-h[k]-1.e-9);val+=p*p;
        }
        return val;
    }
    void primitive(int i,int j){
        Face P=a.triangle(i);for(auto& v:P)v=T(v);
        MinPair q;q.d2=best.d2;q.triangles(P,b.triangle(j));
        if(q.d2<best.d2){
            q.x=T.inverse(q.x);q.fa=i;q.fb=j;q.which=target;best=q;
        }
    }
    void visit(int i,int j){
        const Box &s=a.nodes[i],&t=b.nodes[j];
        if(s.left<0&&t.left<0){
            for(int x=s.begin;x<s.end;x++)for(int y=t.begin;y<t.end;y++){
                primitive(a.order[x],b.order[y]);if(best.d2<=enough)return;
            }
            return;
        }
        bool split=t.left<0||(s.left>=0&&len(s.h)>=len(t.h));
        int i0=split?s.left:i,i1=split?s.right:i,j0=split?j:t.left,j1=split?j:t.right;
        double p=lower(i0,j0),q=lower(i1,j1);
        if(q<p){std::swap(i0,i1);std::swap(j0,j1);std::swap(q,p);}
        if(p<best.d2)visit(i0,j0);
        if(best.d2>enough && q<best.d2)visit(i1,j1);
    }
};
struct Engine{
    const mjModel* m; mjData* d;Mesh parts[5];
    std::array<MinPair,3> saved{};double maxd[3][4]{};
    Engine(const mjModel* a):m(a),d(mj_makeData(a)){}
    ~Engine(){mj_deleteData(d);}
    // Output for each loaded finger: separation upper bound, classification,
    // receiving body, pair of triangles. mode 0 retains material witnesses,
    // 1 terminates once a close pair is found, 2 completes the search.
    void run(const double* x,const double* force,int steps,double tol,double* out){
        for(const auto&m:parts)if(m.nodes.empty())throw std::runtime_error("mesh missing");
        for(int i=0;i<steps;i++,out+=15,x+=m->nq,force+=3){
            if(std::max({force[0],force[1],force[2]})<=0.)continue;
            mju_copy(d->qpos,x,m->nq);mj_kinematics(m,d);
            for(int f=0;f<3;f++)if(force[f]>0.){
                const int band=force[f]<1.?0:force[f]<5.?1:force[f]<20.?2:3;
                double& mx=maxd[f][band];double check=std::max(tol,mx+.0005);
                const auto&hand=parts[f];auto& best=saved[f];
                Rigid T[2];for(int k=0;k<2;k++)T[k].relative(d,hand.body,parts[3+k].body);
                int how=0;
                if(best.which>=0)best.d2=len(sub(T[best.which](best.x),best.y));
                if(best.d2>check*check){
                    double limit=tol*tol;
                    Search P{hand,parts[3],T[0],best,0,limit},Q{hand,parts[4],T[1],best,1,limit};
                    Search *A=&P,*B=&Q;
                    if(best.which==1)std::swap(A,B);
                    if(best.which>=0)A->primitive(best.fa,best.fb);
                    if(best.d2>limit && A->lower(0,0)<best.d2)A->visit(0,0);
                    if(best.d2>limit && B->lower(0,0)<best.d2)B->visit(0,0);
                    how=best.d2>limit?2:1;
                }
                if(best.which<0||!std::isfinite(best.d2))throw std::runtime_error("invalid witness");
                double w=std::sqrt(best.d2);
                if(how==2)mx=std::max(mx,w);
                out[5*f]=w;out[5*f+1]=how;out[5*f+2]=best.which;
                out[5*f+3]=best.fa;out[5*f+4]=best.fb;
            }
        }
    }
};
}
using namespace witness;
extern "C" {
Engine* open_check(mjModel*m){try{return new Engine(m);}catch(...){return nullptr;}}
void close_check(Engine*h){delete h;}
int surface(Engine*h,int index,int id,const double*v,int n,const int*f,int count){
    try{if(index<0||index>=5||id<=0||id>=h->m->nbody)return 1;
        h->parts[index].init(id,v,n,f,count);return 0;}catch(...){return 1;}
}
int read_states(Engine*h,const double*q,const double*f,int n,double tol,double* dest){
    try{h->run(q,f,n,tol,dest);return 0;}catch(...){return 1;}
}
void reset_record(Engine*h){for(auto&r:h->maxd)for(auto &x:r)x=0.;}
int primitive_test(const double* A,const double* B,double* result){
    Face p,q;for(int j=0;j<3;j++){p[j]=load(A+3*j);q[j]=load(B+3*j);}
    MinPair w;w.triangles(p,q);
    result[0]=std::sqrt(w.d2);for(int j=0;j<3;j++){result[1+j]=w.x[j];result[4+j]=w.y[j];}
    return 0;
}
}
