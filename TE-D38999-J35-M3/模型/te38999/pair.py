"""Passive small-strain FE reduction (N, mm), one metal pair, including the hood.

Cij is measured with load fj applied to the same band used for displacement.
The active set projects all non-tension contacts together, keeping cross-
compliance between bore and spring locations. No extra 98 N/mm shaft spring.
"""
import numpy as np,json,math
from .spec import config,data,read_axes
B=config['contact'];S=config['shell']
def compliance(name):
    path=data/'力学/FE'
    D=json.loads((path/(name+'_info.json')).read_text())
    C=np.loadtxt(path/(name+'_C.csv'),delimiter=',',skiprows=1)
    assert np.allclose(C,C.T) and np.linalg.eigvalsh(C)[0]>0.
    return np.array(D['stations_mm']),C,D

ps,Cp,ps_info=compliance('pin')
ls,Cl,ls_info=compliance('leaf')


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
def datums():
    r=B['entry_d']/2;rb=B['bore_d']/2
    a=B['socket_face'];b=a+B['land'];c=b+(r-rb)/math.tan(math.radians(B['lead_angle_deg']))
    a0=B['cup_entry'];r0=B['cup_opening_d']/2;r1=B['cup_throat_d']/2;b0=a0+r0-r1
    return np.array([a,b,c,a0,b0,b0+.09]),np.array([r,r,rb,rb,r1,r1])
def leaf_r(s):
    r=B['leaf_r']
    return np.interp(s,[B['leaf_start'],B['leaf_s'],B['leaf_s']+B['leaf_axial_flat'],B['leaf_end']],
                     [B['leaf_mouth_r'],r,r,B['leaf_base_r']])
def leaf_outer(s):
    return np.interp(s,[B['leaf_start'],B['leaf_s']+B['leaf_axial_flat'],B['leaf_end']],
                     [B['leaf_outside_at_lead'],B['leaf_r']+B['leaf_t'],B['leaf_base_r']+B['leaf_t']])
def transverse(y,R,ri):
    """Opening of a curved leaf across a transverse eccentricity.

    In a section normal to the pin, the loaded arc keeps its base radius ri.
    The normal is common to both circles until the edge of the slit is reached.
    Thereafter, use the rounded pin against the actual slit edge. The affine
    correction is tangent at y, and goes to zero for an on-axis pair.
    """
    a=.5*B['slot_width'];h=np.sqrt(ri*ri-a*a)
    delta=ri-R;v=np.abs(y);inside=v<=delta*h/ri
    # Pin outside of both lips is not part of the captured regime.
    safe=np.sqrt(np.maximum(1.e-18,delta*delta-v*v))
    edge=np.sqrt(np.maximum(1.e-18,R*R-(h-v)**2))
    correction=np.where(inside,delta-safe,delta-a+edge)
    slope=np.where(inside,v/safe,(h-v)/edge)
    valid=inside|(h-v<R)
    # Curvature for a damped Newton step. Outside the finite arc the edge
    # is concave and its negative Hessian contribution is omitted from the
    # positive approximate metric. Energy and force still use the true edge.
    curvature=delta**2/np.maximum(safe,1.e-12)**3
    return np.where(valid,correction,-1.),np.where(valid,np.sign(y)*slope,0.),np.where(inside,curvature,0.)

def cell_geometry(ndiv=1):
    """Include flat, bore throat, metal lip and cup. Additional points in converged checks."""
    d,r=datums()
    line=[d[0],d[1],d[2],d[3]-1.e-6,d[3],d[4],d[5],1.805]
    rad=[r[0],r[1],r[2],r[3],B['cup_opening_d']/2,r[4],r[5],B['cup_shell_inner']]
    def finer(z,n):
        return np.r_[*[np.linspace(a,b,num=m*n,endpoint=False) for a,b,m in zip(z,z[1:],[1,5,2,1,3,1,1])],z[-1]]
    d=finer(line,ndiv);r=finer(rad,ndiv)
    # The pin can enter the unslotted portion before shoulder contact.
    # Its clearance is smaller than in the protection tube.
    post=np.linspace(B['leaf_end'],B['cup_depth'],3*ndiv+1)
    d=np.r_[d,post];r=np.r_[r,np.full_like(post,B['leaf_base_r'])]
    # The discontinuity at the entrance is behind the insert.
    l=np.r_[*[np.linspace(a,b,ndiv,endpoint=False) for a,b in zip(ls,ls[1:])],ls[-1]]
    return d,r,l
def cell(D,offset=(0.,0.),tilt=(0.,0.),diam=B['pin_d'],scale_pin=1.,scale_leaf=1.,
         k_wall=1800.,k_hood=4800.,k_patch=6000.,root_spring=None,ndiv=1,mu=None,debug=False,gauge=False,port=False,tangent_mm=None):
    """Isolated #22D pair at a static axial station. Reference offset is at the plug lip.
    Small tilt is d(offset)/d(plug s), radians. Output is a load to maintain
    this pose, not a motion prescription. Conditions: keys registered, no wrong-hole
    pairing, no buckling. A face impact returns blocked, never a forced pass.
    """
    off=np.asarray(offset,float);tilt=np.asarray(tilt,float)
    z,rad,l=cell_geometry(ndiv)
    tip=B['pin_z'];over=D-tip-B['socket_face']
    if over>=0 and np.linalg.norm(off+tilt*tip)+B['pin_tip_flat_d']/2>=B['entry_d']/2:
        return dict(blocked=True,face_overlap_mm=over)
    if tangent_mm is not None:
        # Restrict refinement to the portion of the pin nose which can
        # be the common tangent of the rounded cap and a bending leaf.
        rad_arc=.5*diam if gauge else B['pin_tip_arc_radius']
        flat=0. if gauge else .5*B['pin_tip_flat_d']
        mid=D-tip-math.sqrt(rad_arc**2-(rad_arc-.5*diam+flat)**2)
        lo=max(l[0],mid-.001);hi=min(l[-1],mid+.17)
        if hi>=lo:
            l=np.unique(np.r_[l,np.arange(lo,hi,tangent_mm)])
        extra=[k for k in (mid,mid+rad_arc*math.sqrt(.5))if z[0]<k<1.804]
        if extra:
            zz=np.unique(np.r_[z,extra]);rad=np.interp(zz,z,rad);z=zz
    assert B['leaf_count']==2
    n=len(z);L=len(l)
    s=D-np.r_[z,l];R=pin_tip(s,diam,gauge)
    centers=off+s[:,None]*tilt
    C=Cp*scale_pin*(B['pin_d']/diam)**4
    if root_spring:
        kt,kr=root_spring
        C=C+1./kt+np.outer(B['pin_support']-ps,B['pin_support']-ps)/kr
    A=np.zeros_like(C)if gauge else np.linalg.cholesky(C)
    # The small local indentation belongs to the FE stations, not to
    # each quadrature point. Refining the tangent then preserves compliance.
    H=np.linalg.cholesky(Cl*scale_leaf+np.eye(len(ls))/k_patch)
    k_constraint=2.e5   # N/mm, constraint regularisation after local compliance
    # Coordinates are whitened by the FE port Cholesky factors. The quadratic
    # strain energy is q.q/2, with one vector per bending direction and jaw.
    npin,nleaf=len(ps),len(ls);N=2*(npin+nleaf)
    X=np.zeros((n+L,N));Y=np.zeros_like(X);V=np.zeros((2*L,N))
    X[:,:npin]=Y[:,npin:2*npin]=interp(ps,s)@A
    V[:L,2*npin:2*npin+nleaf]=V[L:,2*npin+nleaf:]=interp(ls,l)@H
    Xjaw=np.vstack((X[n:],-X[n:]));Yjaw=np.vstack((Y[n:],Y[n:]))
    xbase=np.r_[centers[n:,0],-centers[n:,0]]
    rfree=leaf_r(l);back=np.tile(leaf_outer(l)-B['cup_shell_inner'],2)
    ri=B['leaf_base_r']+np.interp(l,[B['leaf_start'],B['leaf_s']],[B['leaf_mouth_r']-B['leaf_r'],0.])
    kw=np.where(z<=B['cup_entry'],k_wall,k_hood)
    opening=xbase+np.tile(R[n:]-rfree,2)
    I=np.eye(N)
    def eval_state(q,deriv):
        px=centers[:,0]+X@q;py=centers[:,1]+Y@q
        size=np.hypot(px[:n],py[:n])
        gap=np.minimum(0.,rad-R[:n]-size)
        gap[s[:n]<tip]=0.
        fw=-kw*gap
        Ycorr,der,curv=transverse(py[n:],R[n:],ri)
        u=V@q
        extension=opening+Xjaw@q+np.tile(Ycorr,2)-u
        extension[np.tile(s[n:]<tip,2)]=0.
        fc=k_constraint*np.maximum(extension,0.)
        fb=k_hood*np.maximum(back+u,0.)
        E=.5*(q@q-fw@gap+(fc@fc)/k_constraint+(fb@fb)/k_hood)
        if not deriv:return E
        r=np.maximum(1.e-16,size)
        nx,ny=px[:n]/r,py[:n]/r
        T=np.c_[nx,ny];U=np.c_[np.repeat([1.,-1.],L),np.tile(der,2)]
        Jw=nx[:,None]*X[:n]+ny[:,None]*Y[:n]
        Jr=ny[:,None]*X[:n]-nx[:,None]*Y[:n]
        Jl=Xjaw+np.tile(der,2)[:,None]*Yjaw-V
        g=q+Jw.T@fw+Jl.T@fc+V.T@fb
        if np.linalg.norm(g,np.inf)<2.e-8:
            return E,g,None,fw,fc,fb,T,U,u
        K=I.copy()
        for Z,S in ((Jw,kw*(fw>0.)),(Jr,fw/r),(Jl,k_constraint*(fc>0.)),(V,k_hood*(fb>0.)),(Yjaw,fc*np.tile(curv,2))):
            j=S>0.;M=Z[j]
            if len(M):K+=M.T@(S[j,None]*M)
        return E,g,K,fw,fc,fb,T,U,u
    q=np.zeros(N)
    for count in range(96):
        E,g,K,fw,fc,fb,T,U,u=eval_state(q,True)
        if K is None:break
        step=np.linalg.solve(K,g)
        pred=step@g;alpha=1.
        while eval_state(q-step*alpha,False)>E-.0001*alpha*pred+5.e-15*max(1.,E):
            alpha*=.5
            if alpha<2.e-11:raise ValueError(('contact step failed',D,offset))
        q-=alpha*step
    else:raise ValueError(('contact iteration failed',D,offset,np.max(abs(g))))
    # Reaction balance in work-conjugate coordinates and residual mismatch.
    f=fw@T+fc@U;mom=(fw*s[:n])@T+(fc*np.tile(s[n:],2))@U
    pn=np.c_[A@q[:npin],A@q[npin:2*npin]]
    fc_rad=fc*np.linalg.norm(U,axis=1)
    friction=B['leaf_mu']if mu is None else mu
    resid=np.max(abs(np.r_[X@g,Y@g,V@g]))
    result=dict(blocked=False,energy_Nmm=float(E),lateral_N=f.tolist(),moment_gradient_Nmm=mom.tolist(),
        drag_N=float(friction*fc_rad.sum()+B['bore_mu']*fw.sum()),leaf_sum_N=float(fc_rad.sum()),leaf_opening_N=float(fc.sum()),
        leaf_peak_N=float(np.max(fc_rad.reshape(2,L).sum(1))),bore_N=float(fw[z<B['cup_entry']].sum()),
        hood_N=float(fw[(z>=B['cup_entry'])&(z<B['leaf_end'])].sum()),post_N=float(fw[z>=B['leaf_end']].sum()),
        backing_N=float(fb.sum()),lever_deflection_mm=float(np.linalg.norm(pn[0])),
        leaf_max_mm=float(np.abs(u).max()),gap_residual_mm=float(resid),duality_Nmm=float(abs(q@g)),
        pin_support_moment_Nmm=float(np.linalg.norm(f*B['pin_support']-mom)))
    if port:
        # Work derivative at the equilibrium. A pin load moves along its
        # flexible shaft when D changes. Include that term in the axial force.
        rd=diam/2 if gauge else B['pin_tip_arc_radius']
        flat=0. if gauge else .5*B['pin_tip_flat_d']
        land=tip+math.sqrt(rd**2-(rd-.5*diam+flat)**2)
        t=np.clip(land-s,0.,land-tip)
        dr=t/np.sqrt(np.maximum(rd*rd-t*t,1.e-20))
        ix=np.clip(np.searchsorted(ps,s,side='right'),1,len(ps)-1)
        dpx=(pn[ix]-pn[ix-1])/(ps[ix]-ps[ix-1])[:,None]
        dpx[(s<=ps[0])|(s>=ps[-1])]=0.
        dpx+=tilt
        def load(f,W,zline,slope,delta):
            radial=f*np.linalg.norm(W,axis=1)
            vals=f@W
            axial=radial@slope+f@np.einsum('ij,ij->i',delta,W)
            return [*vals,axial,float(radial@zline)]
        groups=[load(fw,T,z,dr[:n],dpx[:n])]
        for part in (slice(0,L),slice(L,None)):
            groups.append(load(fc[part],U[part],l,dr[n:],dpx[n:]))
        result['port']=np.array(groups)
    if debug:result.update(iterations=count+1,pin_deflection_mm=pn,leaf_deflection_mm=u.reshape(2,L),
           pressure_N=np.r_[fw,fc,fb],contact_force_per_leaf=fc.reshape(2,L),leaf_stations=l)
    return result

def axial(D,eps=2.e-5,**kw):
    """Symmetric virtual-work derivative, including the moving load point."""
    q=cell(D,**kw)
    if q['blocked']:return q
    a,b=cell(D-eps,**kw),cell(D+eps,**kw)
    k=(b['energy_Nmm']-a['energy_Nmm'])/(2*eps)
    q.update(elastic_axial_N=k,insert_N=k+q['drag_N'],withdraw_N=q['drag_N']-k)
    return q


