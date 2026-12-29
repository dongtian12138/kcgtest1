// Rigid frame definitions, kg/mm/s/rad. There is no robot in this test fixture.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <cstdio>
#include <mujoco/mujoco.h>
namespace gauge {
using V3=std::array<double,3>;
using R3=std::array<double,9>;
constexpr double rad=3.14159265358979323846/180;
inline V3 cross(const V3& x,const V3& y){V3 z;mju_cross(z.data(),x.data(),y.data());return z;}
inline V3 map3(const R3& r,const V3& v){V3 w;mju_mulMatVec3(w.data(),r.data(),v.data());return w;}
inline R3 angles(double x,double y,double z){
 const double u=std::cos(x),v=std::sin(x),w=std::cos(y),p=std::sin(y),s=std::cos(z),t=std::sin(z);
 return {w*s,-w*t,p,u*t+v*p*s,u*s-v*p*t,-v*w,v*t-u*p*s,v*s+u*p*t,u*w};
}
struct Pose{
 R3 r; V3 p;
 V3 apply(V3 x) const {auto v=map3(r,x);for(int j=0;j<3;j++)v[j]+=p[j];return v;}
 Pose inverse() const {R3 rt={r[0],r[3],r[6],r[1],r[4],r[7],r[2],r[5],r[8]};return {rt,map3(rt,{-p[0],-p[1],-p[2]})};}
};
}
