// Compute the least translation that removes overlap for one pair of finite
// starts. This supplements the original bounded lookup only where it fails.
// For a triangle pair, the forbidden translations form one convex polytope
// (their Minkowski difference). Its supporting planes are obtained by SAT.
// For several triangle pairs the forbidden region is their union.
//
// Branch on the faces of a polytope containing the current trial translation.
// Each child requires one external half-space. The closest point in the
// accumulated half-spaces is a lower bound on the norm of any descendant.
// Projecting a violated half-space reduces the dimension by one. Refuse
// uncertified answers on budget exhaustion. Lengths are in millimetres.
#pragma once
#include "surface.hpp"
#include <array>
#include <vector>
#include <cmath>
#include <stdexcept>
namespace envelope {
using namespace threaded;
struct Axis {V n;double h;int id;int ia,ib;};
struct Cell {
    int a,b,m=0;
    std::array<Axis,34> plane;
};
struct Search {
    std::vector<Cell> zones;
    std::vector<const Axis*> stack,solution;
    long count=0;
    double best2=0.,radius=.080,extra=0.;
    V best{};
    int deepest=0;
    double max_radius=0.,zspan=0.,width=0.,minz=0.,maxz=0.,p_error=0.,twist_residual=0.;
    int intersecting=0,used=0;
    V axis0{};
    double signed_arm=0.;

    bool add(Scene::Tri x,Scene::Tri y,int a,int b){
        Cell t{};t.a=a;t.b=b;
        auto split=[&](V axis,int id){
            double l=axis.norm2();
            if(l<1.e-25)return true;
            V n=axis*(1./std::sqrt(l));
            double u=n.dot(x.p[0]-y.p[0]);
            double f=n.dot(x.p[1]-x.p[0]),g=n.dot(x.p[2]-x.p[0]);
            double h=n.dot(y.p[1]-y.p[0]),j=n.dot(y.p[2]-y.p[0]);
            double d0=u+max(0.,max(f,g))-min(0.,min(h,j))+extra;
            double d1=-u-min(0.,min(f,g))+max(0.,max(h,j))+extra;
            if(d0< -radius||d1< -radius)return false;
            if(d0<=radius)t.plane[t.m++]={n,d0,id,a,b};
            if(d1<=radius)t.plane[t.m++]={-n,d1,id,a,b};
            return true;
        };
        if(!split(x.n,0)||!split(y.n,1))return false;
        for(int i=0;i<3;i++)for(int j=0;j<3;j++){
            V u=x.edge(i),v=y.edge(j);
            if(!split(u.cross(v),2+i*3+j))return false;
        }
        if(x.n.cross(y.n).norm2()<=1.e-20)for(int i=0;i<3;i++){
            if(!split(x.n.cross(x.edge(i)),11+i)||!split(y.n.cross(y.edge(i)),14+i))return false;
        }
        bool active=true;
        for(int j=0;j<t.m;j++)if(t.plane[j].h < -2.e-10)active=false;
        if(active){
            if(!intersecting){
                axis0=y.p[0];axis0.z=0.;axis0=axis0.unit();
                minz=maxz=y.p[0].z;
            }
            for(auto p:y.p){
                minz=min(minz,p.z);maxz=max(maxz,p.z);
                p.z=0.;max_radius=max(max_radius,(p.unit()-axis0).norm2());
            }
            ++intersecting;
        }
        zones.push_back(t);
        return true;
    }
    // Project onto the new plane in its intersection with all earlier halfspaces.
    bool bound(const Axis& z,V& q) const {
        q=z.n*z.h;
        for(int i=0;i<int(stack.size());i++){
            const auto& a=*stack[i];
            if(a.n.dot(q)>=a.h-1.e-12)continue;
            V w=z.n.cross(a.n);
            double l=w.norm2();
            if(l<1.e-24)return false;
            V x=z.n*z.h+w.cross(z.n)*((a.h-z.h*a.n.dot(z.n))/l);
            if(x.norm2()>=best2)return false;
            V u=w*(1./std::sqrt(l));
            double lo=-radius,hi=radius;
            for(int j=0;j<i;j++){
                const auto& b=*stack[j];
                double e=b.h-b.n.dot(x),f=b.n.dot(u);
                if(f>1.e-13)lo=max(lo,e/f);
                else if(f< -1.e-13)hi=min(hi,e/f);
                else if(e>1.e-12)return false;
                if(hi<lo-1.e-12)return false;
            }
            q=x+u*max(lo,min(hi,0.));
        }
        return q.norm2()<best2;
    }
    void search(V x){
        if(++count>500000||stack.size()>150)throw std::runtime_error("branch budget");
        deepest=max(deepest,int(stack.size()));
        const Cell* block=nullptr;double depth=2.e-11;
        for(const auto& c:zones){
            double gap=1.e9;
            for(int i=0;i<c.m;i++){
                const auto& h=c.plane[i];
                gap=min(gap,h.h-x.dot(h.n));
                if(gap<=depth)break;
            }
            if(gap>depth){block=&c;depth=gap;}
        }
        if(!block){solution=stack;best=x;best2=x.norm2();return;}
        struct Next {double l;V p;const Axis* a;};
        Next choices[34];int k=0;
        for(int j=0;j<block->m;j++){
            const Axis& e=block->plane[j];
            if(e.h>0.&&e.h*e.h>=best2)continue;
            V q;if(!bound(e,q))continue;
            int slot=k++;
            while(slot>0 && choices[slot-1].l>q.norm2()){choices[slot]=choices[slot-1];--slot;}
            choices[slot]={q.norm2(),q,&e};
        }
        for(int i=0;i<k&&choices[i].l<best2;i++){
            auto& c=choices[i];
            stack.push_back(c.a);search(c.p);stack.pop_back();
        }
    }
    // Locate each active facet of the configuration obstacle in physical space.
    // The motion that separates the pair is a translation of B by best.
    V position(Scene& s,const Axis& q){
        auto a=s.worldA(q.ia),b=s.worldB(q.ib);
        for(auto& x:a.p)x=x-best;
        V result{};double near=1.e9;
        auto keep=[&](V p,V r){
            double d=(p-r).norm2();
            if(d<near){near=d;result=(p+r+best)*.5;}
        };
        auto face=[&](V p,const Scene::Tri& m){
            V r=p-m.n*m.n.dot(p-m.p[0]);
            for(int i=0;i<3;i++)
                if(m.n.cross(m.edge(i)).dot(r-m.p[i])< -1.e-12)return;
            keep(p,r);
        };
        auto segment=[&](V p,V r,V v){
            keep(p,r+v*min(1.,max(0.,v.dot(p-r)/v.norm2())));
        };
        for(int i=0;i<3;i++){
            face(a.p[i],b);face(b.p[i],a);
            for(int j=0;j<3;j++){
                V p=a.p[i],v=a.edge(i),r=b.p[j],u=b.edge(j),w=v.cross(u),t=r-p;
                segment(p,r,u);segment(r,p,v);
                if(w.norm2()<1.e-25)continue;
                double pa=t.cross(u).dot(w)/w.norm2(),pb=t.cross(v).dot(w)/w.norm2();
                if(pa>=0.&&pa<=1.&&pb>=0.&&pb<=1.)keep(p+v*pa,r+u*pb);
            }
        }
        p_error=max(p_error,std::sqrt(near));
        return result;
    }
    Point response(Scene& s){
        if(best2<1.e-22)return {};
        double d=std::sqrt(best2);V n=best*(1./d);
        std::vector<const Axis*> active;
        for(auto h:solution)if(std::abs(h->n.dot(best)-h->h)<1.e-9)active.push_back(h);
        // KKT coefficients for the normal displacement. At most three
        // independent planes suffice in translation space.
        std::array<double,3> alpha{};
        std::array<const Axis*,3> axis{};
        auto use=[&](int count,const Axis* a,const Axis* b,const Axis* c,double x,double y,double z){
            if(min(x,min(y,z))< -1.e-8)return;
            V w=a->n*x;
            if(b)w=w+b->n*y;
            if(c)w=w+c->n*z;
            if((w-n).norm2()>1.e-16)return;
            axis={a,b,c};alpha={x,y,z};used=count;
        };
        for(auto a:active)if(!used)use(1,a,nullptr,nullptr,1.,0.,0.);
        for(auto a:active)for(auto b:active)if(!used){
            V v=a->n.cross(b->n);double l=v.norm2();
            if(l>1.e-20)use(2,a,b,nullptr,n.cross(b->n).dot(v)/l,a->n.cross(n).dot(v)/l,0.);
        }
        if(!used)for(auto a:active)for(auto b:active)for(auto c:active)if(!used){
            double det=a->n.dot(b->n.cross(c->n));
            if(std::abs(det)>1.e-12)use(3,a,b,c,n.dot(b->n.cross(c->n))/det,
                    n.dot(c->n.cross(a->n))/det,n.dot(a->n.cross(b->n))/det);
        }
        if(!used)throw std::runtime_error("no supporting translation");
        V p{},moment{};double weight=0.;
        for(int i=0;i<used;i++){
            V r=position(s,*axis[i]);
            p=p+r*alpha[i];weight+=alpha[i];moment=moment+r.cross(axis[i]->n)*alpha[i];
        }
        p=p*(1./weight);
        p=p+n.cross(moment-p.cross(n));
        // The part of the generalized moment parallel to n is not
        // representable by moving the contact point. Keep it in the normal
        // Jacobian of a multi-facet reaction. Zero below roundoff only.
        signed_arm=moment.dot(n);
        if(used==1||std::abs(signed_arm)<64.*2.220446049250313e-16*std::sqrt(p.norm2()))
            signed_arm=0.;
        twist_residual=std::sqrt((moment-p.cross(n)-n*signed_arm).norm2());
        if(p_error>1.e-6)throw std::runtime_error("unresolved physical witness");
        return {-d,p,n,{axis[0]->ia,axis[0]->ib,4}};
    }
    bool solve(Scene& s,int ka,int kb){
        max_radius=zspan=width=p_error=twist_residual=signed_arm=0.;intersecting=used=0;
        zones.clear();solution.clear();stack.clear();
        best2=radius*radius;best={};count=0;deepest=0;
        const int mb=s.B.f.size()/3;
        const V v{radius+1.e-8,radius+1.e-8,radius+1.e-8};
        for(int i=ka*int(s.A.f.size()/3);i<(ka+1)*int(s.A.f.size()/3);i++){
            auto a=s.worldA(i);
            Box q;for(auto u:a.p)q.add(u);
            s.faces.query({q.lo-v,q.hi+v},0,[&](int j){
                if(j/mb==kb)add(a,s.worldB(j),i,j);
            });
        }
        zspan=maxz-minz;width=std::sqrt(max_radius);
        search({});
        return best2<radius*radius;
    }
};
}
