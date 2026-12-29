"""Frictionless self-contact at the elastomer root fillet/shelf.
Conservative differentiable point-segment log barrier with an explicit
edge intersection check in the line search. Units mm and N at G=1 MPa.
"""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree
def cross(v,w):return v[...,0]*w[...,1]-v[...,1]*w[...,0]
class Self:
    def __init__(self,model):
        x=model.x;e=model.boundary
        self.w=np.zeros(len(x));self.edges=e
        dl=np.linalg.norm(x[e[:,0]]-x[e[:,1]],axis=1)
        np.add.at(self.w,e.ravel(),np.repeat(dl*.5,2))
        self.w*=x[:,0]*2*np.pi
        self.dhat=.0035/model.m
        self.kappa=5./self.dhat
    def evaluate(self,p,hessian):
        # Every non-adjacent segment pair is considered. The midpoint radius
        # bound is larger than the sum of their half-lengths plus the barrier.
        e=self.edges
        xy=p[e];lengths=np.linalg.norm(xy[:,1]-xy[:,0],axis=1)
        tree=cKDTree(xy.mean(1))
        ij=tree.query_pairs(lengths.max()+self.dhat,output_type='ndarray')
        p1,p2=e[ij[:,0]],e[ij[:,1]]
        a,b=p[p1].transpose(1,0,2)
        c,d=p[p2].transpose(1,0,2)
        crossed=(cross(b-a,c-a)*cross(b-a,d-a)<0.)&(cross(d-c,a-c)*cross(d-c,b-c)<0.)
        if crossed.any():return np.inf,None,None,None
        pairs=np.vstack([np.column_stack((p1[:,0],p2)),np.column_stack((p1[:,1],p2)),
                         np.column_stack((p2[:,0],p1)),np.column_stack((p2[:,1],p1))])
        pairs=pairs[(pairs[:,0]!=pairs[:,1])&(pairs[:,0]!=pairs[:,2])]
        p0,p1,p2=p[pairs].transpose(1,0,2)
        v=p2-p1;v2=(v*v).sum(1)
        t=np.clip(((p0-p1)*v).sum(1)/v2,0,1)
        delta=p0-p1-t[:,None]*v;d=np.linalg.norm(delta,axis=1)
        mask=d<self.dhat;dist=d.min()
        if not mask.any():return 0.,None,None,dist
        if dist<=1.e-10:return np.inf,None,None,dist
        use=np.nonzero(mask)[0];_,one=np.unique(pairs[use],axis=0,return_index=True)
        subset=use[one]
        d=d[subset];t=t[subset];v=v[subset];v2=v2[subset];delta=delta[subset];pair=pairs[subset]
        k=.5*self.w[pair[:,0]]*self.kappa
        h=self.dhat
        E=(h*h)*k@(d/h-1-np.log(d/h))
        if not hessian:return E,None,None,dist
        # Exact distance Hessian under interior projection or endpoint clamping.
        n=delta/d[:,None]
        L=np.stack([np.ones_like(t),t-1.,-t],axis=1)
        B=(L[:,None,:,None]*np.eye(2)[None,:,None,:]).reshape(-1,2,6)
        Bt=B.transpose(0,2,1)
        grad=(Bt@n[...,None])[:,:,0]
        w=(Bt@v[...,None])[:,:,0]+np.column_stack([delta*0.,-delta,delta])
        w[(t<=0)|(t>=1)]=0.
        gg=grad[:,:,None]*grad[:,None,:]
        hc=(Bt@B-gg-w[:,:,None]*w[:,None,:]/v2[:,None,None])/d[:,None,None]
        d1=k*h*(1.-h/d);d2=k*(h/d)**2
        dofs=(pair[:,:,None]*2+np.arange(2)).reshape(-1,6)
        ids=np.broadcast_to(dofs[:,:,None],(len(d),6,6))
        jj=ids.transpose(0,2,1)
        dg=np.bincount(dofs.ravel(),weights=(d1[:,None]*grad).ravel(),minlength=p.size)
        tangent=d2[:,None,None]*gg+d1[:,None,None]*hc
        K=coo_matrix((tangent.ravel(),(ids.ravel(),jj.ravel())),shape=(p.size,p.size)).tocsr()
        return E,dg,K,dist

