"""S4 配对接触的内禀弹性算法。各厚度独立采用双槽实体的三维柔度矩阵。"""
from 材料参数 import *
def load_leaf(t_um,level=4):
    global Cl,ls,z,r
    f='leaf_%03d_L%d'%(t_um,level)
    B['leaf_t']=t_um/1000.
    B['leaf_outside_at_lead']=B['leaf_r']+B['leaf_t']
    ls=np.array(json.loads((result/(f+'.json')).read_text())['stations_mm'])
    Cl=np.loadtxt(result/(f+'_C.csv'),delimiter=',',skiprows=1)
    assert np.allclose(Cl,Cl.T) and np.linalg.eigvalsh(Cl)[0]>0.
    z=np.r_[ls,B['leaf_end']]
    r=leaf_r(z)

def projection(A,d,tol=2.e-10):
    """Convex unilateral work problem: f>=0, Af-d>=0, f.(Af-d)=0.
    Lawson-Hanson style active set with a feasible line search.
    """
    f=np.zeros(len(d)); active=np.zeros(len(d),dtype=bool)
    it=0
    while True:
        g=d-A@f
        j=np.argmax(np.where(~active,g,-np.inf))
        if active[j] or g[j]<=tol:break
        active[j]=True
        while True:
            it+=1
            if it>len(d)*6:raise ValueError('nonconvergent compliance')
            k=np.flatnonzero(active)
            sub=A[np.ix_(k,k)]
            # Three supporting tangents inside one line element use just
            # two shape functions. Pivot along the zero-energy direction
            # to remove a redundant tangent without artificial stiffening.
            if len(k)>1:
                eig,Q=np.linalg.eigh(sub)
                null=Q[:,eig<=eig[-1]*2.e-13]
                if null.size:
                    direction=null@(null.T@d[k])
                    if not np.any(direction<-1.e-17):
                        raise ValueError('no bounded contact reaction')
                    leaving=direction<-1.e-17
                    ratios=np.where(leaving,-f[k]/np.where(leaving,direction,1.),np.inf)
                    step=np.argmin(ratios)
                    f[k]=np.maximum(0.,f[k]+ratios[step]*direction)
                    f[k[step]]=0.;active[k[step]]=False
                    continue
            sol=np.linalg.solve(sub,d[k])
            if sol.min()>0.:
                f[k]=sol
                break
            bad=sol<=0.
            denom=f[k[bad]]-sol[bad]
            ratios=np.divide(f[k[bad]],denom,out=np.zeros_like(denom),where=denom>1.e-25)
            alpha=np.min(ratios)
            f[k]+=(sol-f[k])*alpha
            drop=active&(f<=1.e-14)
            drop[k[bad][np.argmin(ratios)]]=True
            active[drop]=False;f[drop]=0.
    return f,A@f-d

def interp(plan,x):
    hi=np.clip(np.searchsorted(plan,x,side='right'),1,len(plan)-1)
    u=np.clip((x-plan[hi-1])/(plan[hi]-plan[hi-1]),0.,1.)
    a=np.zeros((len(x),len(plan)));ii=np.arange(len(x))
    a[ii,hi-1]=1-u;a[ii,hi]=u
    return a

def pin_tip(s,diam=B['pin_d'],gauge=False):
    a=B['pin_z'];R=B['pin_tip_arc_radius'];r=diam/2;flat=B['pin_tip_flat_d']/2
    if gauge:R=r;flat=0.
    end=a+math.sqrt(R**2-(R-r+flat)**2)
    w=np.clip(end-s,0,end-a)
    return np.where(s>=a,r-R+np.sqrt(np.maximum(0.,R**2-w*w)),0.)
def leaf_r(s):
    r=B['leaf_r']
    return np.interp(s,[B['leaf_start'],B['leaf_s'],B['leaf_s']+B['leaf_axial_flat'],B['leaf_end']],
                     [B['leaf_mouth_r'],r,r,B['leaf_base_r']])
def leaf_outer(s):
    return np.interp(s,[B['leaf_start'],B['leaf_s']+B['leaf_axial_flat'],B['leaf_end']],
                     [B['leaf_outside_at_lead'],B['leaf_r']+B['leaf_t'],B['leaf_base_r']+B['leaf_t']])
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
