"""Passive small-strain FE reduction (N, mm), single cell and spring shield.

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
bs,Cb,bs_info=compliance('shield')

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
            sol=np.linalg.solve(A[np.ix_(k,k)],d[k])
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
def shield_r(s):
    return np.interp(s,[8.12,8.232,8.805,9.363,9.932,10.505,11.078,11.649,12.21,12.76,13.319,13.488],
                    [17.682,17.769,17.949,18.09,18.181,S['band_outer_r'],18.212,18.15,18.04,17.879,17.59,17.515])
def cell_geometry(ndiv=1):
    """Include flat, bore throat, metal lip and cup. Additional points in converged checks."""
    d,r=datums()
    line=[d[0],d[1],d[2],d[3]-1.e-6,d[3],d[4],d[5],1.805]
    rad=[r[0],r[1],r[2],r[3],B['cup_opening_d']/2,r[4],r[5],B['cup_shell_inner']]
    def finer(z,n):
        return np.r_[*[np.linspace(a,b,num=m*n,endpoint=False) for a,b,m in zip(z,z[1:],[1,5,2,1,3,1,1])],z[-1]]
    d=finer(line,ndiv);r=finer(rad,ndiv)
    # The discontinuity at the entrance is behind the insert.
    l=np.r_[*[np.linspace(a,b,ndiv,endpoint=False) for a,b in zip(ls,ls[1:])],ls[-1]]
    return d,r,l
def cell(D,offset=(0.,0.),tilt=(0.,0.),diam=B['pin_d'],scale_pin=1.,scale_leaf=1.,
         k_wall=1800.,k_hood=4800.,k_patch=6000.,root_spring=None,ndiv=1,mu=None,debug=False,gauge=False):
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
    nleaf=B['leaf_count'];L=len(l);K=len(ls)
    dirs=np.column_stack([np.cos(np.arange(nleaf)*2*math.pi/nleaf),np.sin(np.arange(nleaf)*2*math.pi/nleaf)])
    contact_z=np.r_[z,np.tile(l,nleaf)]
    N=len(contact_z);s=D-contact_z
    pin_pos=off+s[:,None]*tilt
    R=pin_tip(s,diam,gauge)
    w=interp(ps,s);C0=Cp*scale_pin*(B['pin_d']/diam)**4
    if root_spring:
        kt,kr=root_spring
        C0=C0+1./kt+np.outer(B['pin_support']-ps,B['pin_support']-ps)/kr
    if gauge:C0=C0*0.
    n=len(z); rr=leaf_r(l)
    # Linear springs for local face compliance, independent of the cantilever.
    local=np.where(z<=B['cup_entry'],1./k_wall,1./k_hood)
    dp=np.linalg.norm(pin_pos[:n],axis=1)
    unit=pin_pos[:n]/np.maximum(1.e-30,dp[:,None])
    unit[dp<1.e-14]=np.array([1.,0.])
    proj=np.repeat(dirs,L,axis=0)
    K0=interp(ls,l)
    branch=K0@(Cl*scale_leaf)@K0.T
    # Prebuild leaf and backing operators. Positive f on the inside opens a finger.
    A0=np.kron(np.eye(nleaf),branch)
    m0=len(A0)
    behind=np.tile(leaf_outer(l)-B['cup_shell_inner'],nleaf)
    ids=np.flatnonzero((s[:n]>=tip)&(R[:n]+dp>=rad-.25))
    extra=[];cases=[]
    for count in range(32):
        loc=np.r_[ids,np.array(extra,dtype=int)]
        nw=len(loc)
        axis=np.vstack([unit[ids],np.array(cases).reshape(-1,2),proj])
        pick=np.r_[loc,np.arange(n,N)]
        w0=w[pick]
        block=(w0@C0@w0.T)*(axis@axis.T)
        if nw:
            block[:nw,:nw]+=((loc[:,None]==loc[None,:])*local[loc,None])*(axis[:nw]@axis[:nw].T)
        diag=np.zeros(len(pick));diag[nw:]=1/k_patch
        block.flat[::len(pick)+1]+=diag
        G=np.zeros((len(pick)+m0,len(pick)+m0))
        G[:len(pick),:len(pick)]=block
        G[nw:,nw:]+=np.block([[A0,-A0],[-A0,A0+np.eye(m0)/k_hood]])
        demand=np.sum(pin_pos[pick]*axis,axis=1)+R[pick]-np.r_[rad[loc],np.tile(rr,nleaf)]
        demand[s[pick]<tip]=-1.
        rhs=np.r_[demand,behind]
        f,g=projection(G,rhs)
        # Check circular wall directions after pin motion; add violated supporting planes.
        F=f[:len(pick)]
        pn=-(C0@(w0.T@(axis*F[:,None])))
        effective=pin_pos[:n]+w[:n]@pn
        if nw:
            np.add.at(effective,loc,-(axis[:nw]*F[:nw,None])*local[loc,None])
        misses=np.linalg.norm(effective,axis=1)+R[:n]-rad
        misses[s[:n]<tip]=-2.
        j=int(misses.argmax())
        if misses[j]<5.e-10:break
        extra.append(j);cases.append(effective[j]/np.linalg.norm(effective[j]))
    else:raise ValueError('circular contact iteration did not close')
    fc=F[nw:];u_leaf=(A0@(fc-f[len(pick):])).reshape(nleaf,L)
    friction=B['leaf_mu'] if mu is None else mu
    q=dict(blocked=False,energy_Nmm=float(.5*f@rhs),
        lateral_N=(F@axis).tolist(),moment_gradient_Nmm=(F@(axis*s[pick,None])).tolist(),
        drag_N=float(friction*fc.sum()+B['bore_mu']*F[:nw].sum()),leaf_sum_N=float(fc.sum()),
        leaf_peak_N=float(np.max(fc.reshape(nleaf,L).sum(1))),bore_N=float(F[:nw][z[loc]<B['cup_entry']].sum()),
        hood_N=float(F[:nw][z[loc]>=B['cup_entry']].sum()),backing_N=float(f[len(pick):].sum()),
        lever_deflection_mm=float(np.linalg.norm(pn[0])),leaf_max_mm=float(np.abs(u_leaf).max()),
        gap_residual_mm=float(max(0.,misses.max(),-min(g))),duality_Nmm=float(abs(f@g)),
        pin_support_moment_Nmm=float(np.linalg.norm(F@(axis*(B['pin_support']-s[pick,None])))))
    if debug:q.update(pin_deflection_mm=pn,leaf_deflection_mm=u_leaf,pressure_N=f,contact_force_per_leaf=fc.reshape(nleaf,L),leaf_stations=l)
    return q
def axial(D,eps=2.e-5,**kw):
    """Symmetric virtual-work derivative, including the moving load point."""
    q=cell(D,**kw)
    if q['blocked']:return q
    a,b=cell(D-eps,**kw),cell(D+eps,**kw)
    k=(b['energy_Nmm']-a['energy_Nmm'])/(2*eps)
    q.update(elastic_axial_N=k,insert_N=k+q['drag_N'],withdraw_N=q['drag_N']-k)
    return q


def shield_one(D,offset=0.,tilt=0.,mu=.23,scale=1.,slot=0.,k_surface=6500.,debug=False,gradient=True):
    """One EMI tang with bore and inward backstop. D in mm, positive toward socket.
    A moving contact station at the chamfer/straight junction removes axial force
    pulses from a fixed, coarse mesh. Pressure samples share one FE compliance.
    Positive offset is displacement toward the exterior. No time-dependent command.
    """
    z=D-S['entry_chamfer']
    active=(z>bs[0]+1.e-8 and z<bs[-1]-1.e-8 and np.min(abs(bs-z))>1.e-8)
    u=np.r_[bs,z] if active else bs
    r=shield_r(u);k=len(u)
    support=r-S['band_thickness']-17.35
    clearance=S['Rsocket']+slot*(S['Rslot']-S['Rsocket'])
    y=D-u
    bore=clearance+np.maximum(0.,S['entry_chamfer']-y)
    load=r+offset+u*tilt-bore
    load=np.where(y>=0,load,-1.)
    J=interp(bs,u)
    W=scale*(J@Cb@J.T)
    A=np.block([[W,-W],[-W,W]])+np.eye(2*k)/k_surface
    rhs=np.r_[load,-support]
    f,g=projection(A,rhs)
    deflection=W@(f[:k]-f[k:])
    reaction=f[:k];fric=mu*sum(reaction)
    taper=float(reaction[y<S['entry_chamfer']].sum())
    if gradient and load.max()>=-1.e-5 and D<bs[-1]+S['entry_chamfer']+.001:
        eps=.0001
        def energy(loc):return shield_one(loc,offset,tilt,mu,scale,slot,k_surface,False,False)['energy_Nmm']
        taper=(energy(D+eps)-energy(D-eps))/(2*eps)
    ans=dict(bore_N=float(reaction.sum()),support_N=float(f[k:].sum()),deflection_mm=float(max(deflection)),
       energy_Nmm=float(.5*f@rhs),drag_N=float(fric),entry_N=taper,
       residual_mm=float(max(-min(g),0)),insert_N=float(fric+taper),withdraw_N=float(fric-taper),
       contact_span_mm=float(reaction@u/max(1.e-16,reaction.sum())))
    if debug:ans.update(f=f,g=g,u=deflection,abscissa=u)
    return ans

def shield(D,xy=(0.,0.),tilt=(0.,0.),yaw=0.,mu=.23,scale=1.):
    # Shield width is 7.45 deg. For a partially bridging finger the edges
    # still bear on metal. The centreline and full-span cases bracket it.
    angles=np.deg2rad(5.+np.arange(S['band_segments'])*360./S['band_segments'])+yaw
    directions=np.c_[np.cos(angles),np.sin(angles)]
    key=np.deg2rad(np.array(S['N_angles_deg'])+90.)
    width=np.array(S['slot_widths'])
    sep=np.abs((angles[:,None]-key+np.pi)%(2*np.pi)-np.pi)
    slot=(sep+math.radians(7.45/2)<np.arcsin(width*.5/S['Rsocket'])).any(1)
    rows=[]
    for j,v in enumerate(directions):
        rows.append(shield_one(D,offset=v@xy,tilt=v@tilt,slot=float(slot[j]),mu=mu,scale=scale))
    ans={key:float(sum(x[key] for x in rows)) for key in ('bore_N','drag_N','insert_N','withdraw_N','support_N','energy_Nmm')}
    ans['lateral_N']=np.sum([r['bore_N']*u for r,u in zip(rows,directions)],axis=0).tolist()
    ans['active']=sum(r['bore_N']>0 for r in rows)
    return ans
