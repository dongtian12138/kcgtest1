"""Resolve axial change of contact location, including the full matrix Crz.
At a sharp CAD break the adjacent elastic equilibria can have overlapping
D ranges. The lower elastic potential determines the quasistatic envelope.
"""
from 移动校核 import Coupled
from 屏蔽簧力表 import coverage,save
from 移动导出 import interference
from 材料参数 import *
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq
import time,sys
def branch(tab,off,h=.003):
    if off<=S['Rsocket']-S['band_outer_r']:return []
    branches=[];s=tab.s
    for a,b in zip(s[1:-1],s[2:]):
        if a>12.76:break
        n=int(math.ceil((b-a)/h))
        q=np.linspace(a+1.e-7,b-1.e-7,n+1)
        Z=np.array([tab.sweep(x,off)for x in q])
        D=Z[:,0]
        if min(np.diff(D))<=0.:raise ValueError(('unresolved fold',a,b,off,min(np.diff(D))))
        z=Z[:,1:5].copy()
        z[:,2]*=z[:,0]
        fun=PchipInterpolator(D,z,axis=0)
        if branches:
            x1=branches[-1][1]
            prev=branches[-1][2]
            if D[0]<x1-1.e-8:
                diff=lambda x:float(prev(x)[3]-fun(x)[3])
                if diff(D[0])*diff(x1)<0.:join=brentq(diff,D[0],x1)
                else:join=.5*(D[0]+x1)
            else:join=.5*(D[0]+x1)
            branches[-1][1]=join
        else:join=D[0]
        branches.append([join,D[-1],fun,Z])
    return branches
def grid(tab,D,off=0.,h=.003,branches=None):
    if branches is None:branches=branch(tab,off,h)
    v=np.zeros((len(D),4));v[:,2]=tab.crest
    if not branches:return v,{}
    dx=round(float(D[1]-D[0]),10)
    edges=np.r_[D-.5*dx,D[-1]+.5*dx]
    U=np.zeros(len(edges));dU=np.zeros_like(D)
    # Piecewise integrals of Fr, dU/dD, Fr*z. Keep the same averaging
    # window as the elastic derivative for a finite effective local slope.
    I=np.zeros((len(edges),3))
    for x,y,fun,Z in branches:
        clipped=edges.clip(x,y)
        integral=fun.antiderivative()
        I+=(integral(clipped)-integral(x))[:,:3]
        mask=(edges>=x)&(edges<=y)
        U[mask]=fun(edges[mask])[:,3]
        mask=(D>=x)&(D<=y)
        dU[mask]=fun(D[mask])[:,3]
    x,y,fun,Z=branches[-1]
    U[edges>y]=fun(y)[3]
    dU[D>y]=fun(y)[3]
    I+=np.maximum(0.,edges-y)[:,None]*fun(y)[None,:3]
    fr,p,arm=(np.diff(I,axis=0)/dx).T
    fz=np.diff(U)/dx
    # At vanishing contact force a PCHIP of the quadratic onset energy can
    # produce a secant steeper than the physical 45-degree entry chamfer.
    # Use the quadrature of the analytic envelope derivative in that cell.
    singular=(fz>fr+1.e-12)|(fz< -1.e-10)
    if np.any(singular):
        assert max(fr[singular])<1.e-3 or max(abs(fz[singular]))<1.e-6,(off,max(fr[singular]),max(fz[singular]))
        fz[singular]=p[singular]
    active=fr>1.e-10
    assert np.min(fr)>-1.e-9 and np.min(fz)>-2.e-7,(off,min(fr),min(fz),D[np.argmin(fz)])
    v[:,0]=np.maximum(0.,fr)
    v[:,1]=np.where(active,np.maximum(0.,fz),0.)
    v[active,2]=arm[active]/fr[active]
    v[:,3]=dU
    Z=np.vstack([z[-1]for z in branches])
    k=Z[:,1]>0.
    stats=dict(points=len(Z),analytic_quadrature_cells=int(np.sum(singular)),fr_min=float(fr.min()),fz_min=float(fz.min()),
               peak_offset_pressure_N=float(fr.max()),nominal_sliding_N=float(fr[-1]),
               peak_p=float(np.max(fz[active]/fr[active])) if active.any()else 0.,
               max_axial_interpolation_error_N=float(np.max(abs(fz-p))),
               inner_overstep_um=float(max(0.,Z[:,9].max())*1000),
               outer_overstep_um=float(max(0.,Z[:,8].max())*1000),
               max_station_complementarity_Nmm=float(Z[:,10].max()),max_slope_residual_N=float(Z[:,11].max()),
               axial_reverse_margin_mm=float(8.12+Z[:,5].min()-7.96),
               max_iter=int(Z[:,7].max()),integrated_elastic_discrepancy_Nmm=float(abs(np.sum(v[:,1])*dx-dU[-1])))
    return v,stats
def main():
    z=Coupled()
    D=np.linspace(7.75,12.75,1001)
    for off in [.0,-.245,-.15,-.06,.05,.10,.11]:
        t=time.time()
        v,a=grid(z,D,off)
        print(off,round(time.time()-t,2),a)
        if off==0.:
            k=coverage().sum()
            for d in [9.,9.5,9.8,10.,10.22,10.5,11.,12.]:
                i=np.argmin(abs(D-d));f,p,r,u=v[i]
                print(d,*(round(float(x),6)for x in [k*f,k*p,k*(.18*f-p),r,k*u]))
            save(result/'shield_moving_coupled.csv',np.c_[D,interference(D),v[:,:2]*k])
if __name__=='__main__':main()
