"""A posteriori bounds for a moving, piecewise-straight capsule chain.
Covers all integrated states, not continuous swept-volume certification.
"""
import json
import numpy as np
from branch.ready import require
from twin.arm import B_W,H_B
from twin.data import roster
from twin.clearance import maps,links,environment
def positions(path):
    cfg=json.loads((path/'harness.json').read_text())
    n=cfg.get('nodes',17)-1
    w=np.memmap(path/'harness.f64',mode='r',dtype='<f8').reshape(-1,48+6*n)
    require(len(w)>0 and np.isfinite(w).all(),'无完整线束日志')
    x=w[:,32:35+n*3].reshape(-1,n+1,3)
    lengths=np.repeat(np.r_[np.full(6,25.),np.full(10,40.)],n//16)/(n//16)
    require(np.max(abs(np.linalg.norm(np.diff(x,axis=1),axis=2)-lengths))<1.e-7,'线段未保持长度')
    require(w[0,0]==0 and (np.diff(w[:,0])>0.).all() and np.max(abs(w[:,0]-np.arange(len(w))/240.))<.000522,'线束采样时钟错误')
    require(np.max(np.linalg.norm(np.diff(x,axis=0),axis=2)-w[1:,8:9]*1000.)<1.e-6,'线束步间包络有误')
    return w,x
def local(t,x):
    return (x-t[:,None,:3,3])@t[:,:3,:3]
def shellbound(tube,delta,model,r,clock,fan=6.,near_delta=None):
    # Each distance at the midpoint of a time block bounds the entire
    # block after subtracting actual endpoint motion and joint uncertainty.
    # Within one capsule the point-to-surface distance is 1-Lipschitz.
    m=tube.shape[1]-1; factor=m//16
    lengths=np.repeat(np.r_[np.full(6,25.),np.full(10,40.)],factor)/factor
    ncall=0;best=1.e9;where=0.;lower=1.e9
    def visit(a,b):

        nonlocal ncall,best,where,lower
        j=(a+b)//2
        motion=np.linalg.norm(tube[a:b]-tube[j],axis=2)+delta[a:b,None]
        head=float(np.max(motion[:,:factor+1]-delta[a:b,None]+(delta if near_delta is None else near_delta)[a:b,None]))
        motion=motion.max(0)
        seg=np.maximum(motion[1:],motion[:-1])
        seg[:factor]=head
        # Distance to centreline minus the excess radius over the round
        # cable. The spherical cap bound also encloses the fan's flat ends.
        for n in [12//factor,48//factor,192//factor]:
            alpha=(np.arange(n)+.5)/n
            vec=np.diff(tube[j],axis=0)
            pts=tube[j,factor:-1,None,:]+vec[factor:,None,:]*alpha[None,:,None]
            u=(np.arange(4*n)+.5)/(4*n)
            head=tube[j,:factor,None,:]+vec[:factor,None,:]*u[None,:,None]
            d=np.sqrt(model.tree.squared_distance(model.v,model.f,np.vstack((head.reshape(-1,3),pts.reshape(-1,3))))[0])
            v=(np.arange(4*n*factor)+.5)/(4*n*factor)
            q=d[:4*n*factor]-(fan-r)*(1.-v*v*(3.-2.*v))
            clear=d[4*n*factor:].reshape(m-factor,n).min(1)
            ncall+=1
            test=np.r_[q.reshape(factor,-1).min(1)-(25.+1.5*(fan-r))*.5/(4*n*factor),clear-lengths[factor:]*(.5/n)]
            bound=float(np.min(test-seg))
            sample=min(q.min(),clear.min())
            if sample<best:best=float(sample);where=float(clock[j])
            if bound>r+1. or best<=r or b-a>1 or n==192//factor:break
        if bound>r+.35 or b-a==1 or best<=r:
            lower=min(lower,bound)
        else:
            visit(a,j)
            visit(j,b)
    # The open end of this connected polyline must start outside the mesh.
    outside=np.maximum(tube[:,-1]-model.high,model.low-tube[:,-1]).max(1)
    require(np.min(outside-delta)>0,'线束端点需在手爪之外')
    visit(0,len(tube))
    return dict(lower_mm=lower,upper_mm=best,closest_sample_s=where,calls=ncall)
def simple(q,o,r,d):
    # Projection of an entire straight segment is contained in the box of
    # its two endpoints. Use the box for a conservative segment lower bound.
    low=np.minimum(q[:,1:],q[:,:-1]);high=np.maximum(q[:,1:],q[:,:-1])
    if np.ndim(r)==0:
        w=np.maximum(np.maximum(low-o,o-high),0.)
        return float((np.linalg.norm(w,axis=2).min(1)-d).min()-r)
    w=np.maximum(np.maximum(low-o-r,o-r-high),0.)
    return float((np.linalg.norm(w,axis=2).min(1)-d).min())
def audit_rod(t,T,cfg,err,w,x,terminal):
    # Add the post-step last node positions. The residual envelope in the
    # checkpoint covers all steps since the last logged time.
    from twin.harness import nodes
    end=nodes(terminal)
    require(w[-1,0]<=t[-1]+1.e-7 and t[-1]-w[-1,0]<.0048,'线束未覆盖全程')
    last=max(terminal[85]*1.e3,float(np.linalg.norm(end-x[-1],axis=1).max()))
    e=np.r_[np.cumsum(w[:,8]*1.e3),np.sum(w[:,8]*1.e3)+last]
    a=np.searchsorted(w[:,0],t+1.e-8,side='right')-1
    b=np.searchsorted(w[:,0],np.r_[t[1:],t[-1]]-1.e-8,side='left')
    b[-1]=len(w)
    b=np.clip(b,a,len(w))
    # Cumulative sum of measured maxima gives a bound even when the
    # intervals of the two logs do not align.
    delta=e[b]-e[a]+1.e-5
    tube=x[a]
    radius=float(w[0,30])
    m=x.shape[1]-1; factor=m//16
    fan=float(terminal[37])
    require(terminal[38]==25. and fan>=radius,'出线尺寸')
    efan=np.r_[np.cumsum(w[:,35+3*m]*1.e3),np.sum(w[:,35+3*m]*1.e3)+max(terminal[90]*1.e3,float(np.linalg.norm(end[:factor+1]-x[-1,:factor+1],axis=1).max()))]
    near_delta=efan[b]-efan[a]+1.e-5
    records={};d={}
    for name,o,r in environment(cfg):d[name]=simple(tube,np.asarray(o),np.asarray(r),delta)-(fan-radius)
    for i,(name,o,r) in enumerate(links()):d[name]=simple(local(T[:,i],tube),o,r,err[i]+delta)-(fan-radius)
    c=B_W[:3,3]
    d['wrist']=simple(local(T[:,8]@H_B,tube),c,38.,delta+err[8])-(fan-radius)
    for j,(key,shape) in enumerate(maps().items()):
        k=8+j
        require(roster[k]==key,'手爪名称不一致')
        q=local(T[:,k],tube)
        records[key]=shellbound(q,delta+err[k],shape,radius,t,fan,near_delta+err[k])
        d[key]=records[key]['lower_mm']
    # Plug/ring are deliberately joined at the root. The remaining links
    # must be outside a sphere enclosing both, including the full 0.6 mm play.
    d['return_to_plug']=simple(local(T[:,21],tube[:,factor:]),np.array([0.,0.,15.5]),29.5,delta+err[42])
    # If the projection along the end-to-end chord is strictly increasing,
    # the distance between non-adjacent segments is bounded below by the
    # intervening projected length. Fallback to pairwise boxes if necessary.
    v=tube[:,-1]-tube[:,0];v/=np.linalg.norm(v,axis=-1)[:,None]
    ss=np.einsum('ijk,ik->ij',np.diff(tube,axis=1),v)
    # Exclude the immediate material neighbourhood (one 25 mm
    # interval). Adjacent sections overlap by construction.
    lower=sum(ss[:,j:j+m-factor+1] for j in range(factor)).min(1)-2.*delta
    near=lower<=2*radius
    if near.any():
        Q=tube[near];h=np.maximum(Q[:,1:],Q[:,:-1]);l=np.minimum(Q[:,1:],Q[:,:-1])
        y,z=np.triu_indices(m,factor+1)
        yy=[]
        for j in range(0,len(Q),512):
            g=h[j:j+512];k=l[j:j+512]
            dist=np.maximum(0.,np.maximum(k[:,y]-g[:,z],k[:,z]-g[:,y]))
            yy.append(np.linalg.norm(dist,axis=2).min(1))
        lower[near]=np.maximum(lower[near],np.concatenate(yy)-2.*delta[near])
    # A spherical cap around the root is not part of the cable's
    # non-local interaction with itself. Check its full radius against
    # all segments beyond the two adjacent to the root transition.
    fan_box_min=tube[:,:factor+1].min(1)
    fan_box_max=tube[:,:factor+1].max(1)
    l=np.minimum(tube[:,3*factor:-1],tube[:,3*factor+1:])
    h=np.maximum(tube[:,3*factor:-1],tube[:,3*factor+1:])
    g=np.maximum(0.,np.maximum(l-fan_box_max[:,None,:],fan_box_min[:,None,:]-h))
    d['fan_return']=float(np.min(np.linalg.norm(g,axis=2).min(1)-2*delta-fan))
    d['self']=float(lower.min()-radius)
    return dict(cable_anchors={k:q['upper_mm'] for k,q in records.items()},cable_all=d,
        cable_radius=radius,fan_radius=fan,cable_length=550.,cable_nodes=m+1,cover_samples=len(w),hand_trace=records,
        cable_max_between_mm=float(delta.max()),cable_reserve_mm=float(min(d.values())-radius),
        limiting=min(d,key=d.get),table_contact_seconds=float(terminal[89]),max_table_reaction_N=float(terminal[88]))
