// Evaluate the very same row used by the production metal solve.
#include <mujoco/mujoco.h>
#include <stdexcept>
#include <string>
#include <algorithm>
#include <cmath>
#include "力矩投影.hpp"
extern "C" int evaluate(mjModel* m,mjData* d,const double* v,double* result){
    if(m->nv!=6||m->ngeom!=2)return 1;
    mj_step1(m,d);
    if(d->ncon)return 2;
    mjContact c{};
    c.geom1=c.geom[0]=0;c.geom2=c.geom[1]=1;c.dim=1;
    c.efc_address=-1;c.dist=-v[0];c.includemargin=0.;
    c.flex[0]=c.flex[1]=c.elem[0]=c.elem[1]=c.vert[0]=c.vert[1]=-1;
    std::copy_n(v+4,3,c.pos);std::copy_n(v+1,3,c.frame);
    double axis[3]={0.,0.,1.};if(std::abs(v[3])>.85){axis[0]=1.;axis[2]=0.;}
    mju_cross(c.frame+3,axis,c.frame);mju_normalize3(c.frame+3);
    mju_cross(c.frame+6,c.frame,c.frame+3);
    c.solimp[0]=.996;c.solimp[1]=.999;c.solimp[2]=.02;c.solimp[3]=.5;c.solimp[4]=2.;
    c.solref[0]=.0016;c.solref[1]=1.;
    if(mj_addContact(m,d,&c))return 3;
    mj_makeConstraint(m,d);
    if(d->nefc!=1||d->contact[0].efc_address!=0)return 4;
    std::copy_n(d->efc_J,6,result);
    try{normal_pitch(m,d,d->contact[0],v[7]);}
    catch(...){return 5;}
    mj_island(m,d);mj_projectConstraint(m,d);mj_fwdVelocity(m,d);
    const double force[1]={1.};
    mj_mulJacTVec(m,d,result+6,force);
    mj_mulJacVec(m,d,result+12,d->qvel);
    mj_step2(m,d);
    if(!(d->efc_force[0]>0.))return 6;
    for(int i=0;i<6;i++)result[13+i]=d->qfrc_constraint[i]/d->efc_force[0];
    return 0;
}
