"""Continuous on-axis contact of a round-nosed pin with an elastic finger.
Use the same C3D10 condensed flexibility as the lateral pair test. On axis,
the opposing radial reactions cancel. Work and slip include both leaves.
"""
from .pair import np,math,B,Cl,ls,leaf_r,leaf_outer,interp,pin_tip,projection
# Include the fixed base. There is no clamping force on the free, unloaded lip.
z=np.r_[ls,B['leaf_end']]
r=leaf_r(z)
def station(D,diam=B['pin_d'],gauge=False,k_patch=6000.,mu=B['leaf_mu'],tol=4.e-11,offset_r=0.):
    if diam>=min(B['bore_d'],B['cup_throat_d'])or diam<=0:raise ValueError('pin outside on-axis model')
    if mu<0 or k_patch<=0:raise ValueError('material')
    R=.5*diam if gauge else B['pin_tip_arc_radius'];flat=0. if gauge else .5*B['pin_tip_flat_d']
    sph=B['pin_z']+math.sqrt(R**2-(R-.5*diam+flat)**2)
    active=[];f=np.empty(0);u=np.zeros(len(z));du=u.copy()
    # Penetration of a spherical cap against each straight, deflected lip segment
    # has its maximum at an end or where the two tangents coincide.
    C=np.zeros((len(z),len(z)));C[:-1,:-1]=Cl
    Ct=C+np.eye(len(z))/k_patch
    for n in range(28):
        slope=np.diff(r+u)/np.diff(z)
        p=np.maximum(-slope,0)
        where=np.clip(D-sph+R*p/np.hypot(1.,p),z[:-1],z[1:])
        where[slope>=0.]=z[:-1][slope>=0.]
        where=np.minimum(where,D-B['pin_z'])
        gap=pin_tip(D-where,diam,gauge)+offset_r-(r+u)[:-1]-slope*(where-z[:-1])
        gap[where<z[:-1]]=-1.
        i=gap.argmax()
        if gap[i]<=tol:break
        active.append(float(where[i]))
        a=np.array(active);W=interp(z,a)
        rhs=pin_tip(D-a,diam,gauge)+offset_r-W@r
        K=W@Ct@W.T
        f,g=projection(K,rhs,tol*.01)
        keep=f>1.e-11
        active=list(a[keep]);f=f[keep];W=W[keep];rhs=rhs[keep]
        u=Ct@(W.T@f)
        du=C@(W.T@f)
    else:raise ValueError(('no complementarity',D,gap[i]))
    if (leaf_outer(z)+du-B['cup_shell_inner']).max()>1.e-8:raise ValueError('use multi-contact solver with backing')
    nf=B['leaf_count']
    E=ea=fp=fm=sl=0.
    if len(f):
        w=np.maximum(0.,sph-D+np.asarray(active));p=w/np.sqrt(np.maximum(1.e-20,R**2-w*w))
        if max(p)*mu>=1:raise ValueError('wedging')
        E=float(.5*nf*(f@rhs))
        ea=float(nf*(f@p))
        # Resolve normal and tangential reactions onto the radial elastic DOF.
        fp=float(nf*f@(mu*(1.+p*p)/(1.-mu*p)))
        fm=float(nf*f@(mu*(1.+p*p)/(1.+mu*p)))
        sl=float((f@p)/sum(f))
    return dict(D_mm=D,leaf_N=nf*float(f.sum()),elastic_N=ea,drag_in_N=fp,drag_out_N=fm,energy_Nmm=E,
        avg_slope=sl,max_leaf_mm=float(du.max()),min_back_gap_mm=float(np.min(B['cup_shell_inner']-leaf_outer(z)-du)),
        residual_mm=float(max(0.,gap[i])),radial_mm=du,local_mm=u-du,contact_mm=active,loads_N=f)
