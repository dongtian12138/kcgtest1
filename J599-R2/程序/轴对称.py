"""Finite-strain axisymmetric unit cell with an empty or pin-supported central aperture, and a separate annular seal.

Q1 displacement, 3x3 Lobatto distortional quadrature and element-averaged J for
the bulk energy. All forces per unit shear modulus. Contact is frictionless
and unilateral against a prescribed rigid local gauge, with no rigid body DOF.
The tangent below is the exact material/geometric derivative; only the obstacle
normal is frozen during the linear contact solve. Backtrack on the total energy.
"""
import math,json,sys,time
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix,eye
from scipy.sparse.linalg import spsolve
from j599 import config,data
root=data.parent;B=config['contact'];S=config['shell']
def linear(a,b,n):return np.linspace(a,b,n+1)
def stack(seq):return np.r_[seq[0],*[s[1:] for s in seq[1:]]]
class Topology:
    def __init__(self):
        self.nodes=[];self.Elements=[];self.table={}
    def point(self,x,y):
        k=(round(x,11),round(y,11))
        if k not in self.table:
            self.table[k]=len(self.nodes);self.nodes.append([x,y])
        return self.table[k]
    def block(self,r0,r1,z,n):
        previous=None
        for s in z:
            a=r0(s) if callable(r0) else r0
            b=r1(s) if callable(r1) else r1
            row=[self.point(r,s) for r in linear(a,b,n)]
            if previous is not None:
                for j in range(n):
                    self.Elements.append([previous[j],previous[j+1],row[j+1],row[j]])
            previous=row
def geometry(part,m=1,unit=1.2725054,edge='fixed',socket_metal=False):
    t=Topology()
    if part=='lip':
        r=B['lip_hole_unloaded']/2;rf=B['lip_d']/2;ro=B['lip_base_d']/2
        a=B['lip_a'];b=B['lip_b'];c=B['lip_c'];h=B['pin_support'];R=.068
        def wall(z):
            if z<a+R:return rf-R+math.sqrt(max(0.,R**2-(z-a-R)**2))
            return np.interp(z,[a+R,b,c],[rf,rf,ro])
        inner0=B['lip_funnel_start']
        inner=lambda s:np.interp(s,[a,inner0,h],[r,r,B['lip_funnel_end_radius']])
        split=lambda s:ro+(s-c)/(h-c)*.154
        z=stack([linear(a,a+R,2*m),linear(a+R,b,7*m),linear(b,inner0,m),linear(inner0,c,11*m)])
        t.block(inner,wall,z,5*m)
        zb=linear(c,h,7*m)
        t.block(inner,split,zb,5*m)
        t.block(split,unit,zb,6*m)
        step=B['entry_d']/2; z0=-B['socket_face'];f=B['bore_d']/2
        # Rigid bore lip. The solid lies to the right of this directed path.
        # The narrow throat ends at the back of the entry plate.
        # Without the metallic socket it opens into the larger insert bore.
        # A fitted socket adds a flared hood. The unloaded pin channel stays free.
        cup=B['cup_entry'];wide=.790;mouth=B['cup_opening_d']/2;throat=B['cup_throat_d']/2
        front=[[f,-cup],[f,z0-B['land']-step+f],[step,z0-B['land']],[step,z0],[4.,z0]]
        if socket_metal:
            start=cup+mouth-throat
            rear=[[throat,-5.],[throat,-start],[mouth,-cup]]
        else:
            rear=[[wide,-5.],[wide,-cup]]
        cut=np.array(rear+front)
        def inside(p,D):
            R,Z=p.T;d=D-Z
            bore=np.maximum(throat,mouth-(d-cup)) if socket_metal else wide
            front=(R>f)&(Z<D+np.where(R>=step,z0,z0-B['land']-step+R))
            return np.where(d>cup,R>bore,front)
        pos=np.array(t.nodes)
        support=(pos[:,1]>h-1e-8)
        radial=np.zeros(len(pos),bool)  # The empty aperture can contract and distort.
        if edge=='fixed':radial|=pos[:,0]>unit-1e-7
        fixed=np.stack([radial|support,support],axis=1)
        check=lambda p: np.ones(len(p),bool)
        end=S['shoulder']
        begin=a+B['socket_face']+B['land']+step-rf
    else:
        r=S['seal_r_inner'];ro=S['seal_r_outer'];a=S['seal_initial'];h=S['seal_pocket'];c=h-.38
        z=stack([linear(a,a+.20,3*m),linear(a+.2,c,11*m)])
        t.block(r,lambda s:np.interp(s,[a,a+.20],[17.94,18.1]),z,8*m)
        z=linear(c,h,4*m)
        t.block(r,18.1,z,8*m);t.block(18.1,ro,z,9*m)
        step=S['Rguide'];f=17.107
        cut=np.array([[f,-4.],[f,0.],[step,0.],[step,-4.]])
        def inside(p,D):
            R,Z=p.T
            return (R>f)&(R<step)&(Z<D)
        pos=np.array(t.nodes);support=pos[:,1]>h-1.e-8
        fixed=np.stack([support|(pos[:,0]>=ro-1.e-7),support],axis=1)
        check=lambda p:np.ones(len(p),bool)
        begin=a;end=S['shoulder']
    elem=np.array(t.Elements)
    # Boundary follows element orientation. Inspection includes side escape edges.
    e=np.stack([elem,np.roll(elem,-1,axis=1)],axis=-1).reshape(-1,2)
    uu,ids,counts=np.unique(np.sort(e,axis=1),axis=0,return_index=True,return_counts=True)
    surf=e[ids[counts==1]]
    dl=np.linalg.norm(pos[surf[:,0]]-pos[surf[:,1]],axis=1)
    weights=np.zeros(len(pos))
    np.add.at(weights,surf.ravel(),np.repeat(dl*.5,2))
    weights*=pos[:,0]*2*math.pi
    weights[(support)|(~check(pos))]=0
    return pos,elem,fixed,cut,inside,weights,begin,end,surf
def closest(q,cut,inside,D):
    xy=cut+[0,D]
    edge=np.diff(xy,axis=0)
    proj=np.sum((q[:,None,:]-xy[None,:-1,:])*edge[None,:,:],axis=-1)/np.sum(edge**2,axis=1)
    delta=xy[None,:-1,:]+edge[None,:,:]*np.clip(proj,0.,1.)[:,:,None]-q[:,None,:]
    idx=np.argmin(np.sum(delta**2,axis=2),axis=1)
    chosen=delta[np.arange(len(q)),idx]
    d=np.linalg.norm(chosen,axis=1)
    active=inside(q,D)&(d>1.e-13)
    corners=proj[np.arange(len(q)),idx]
    return d*active,chosen/np.maximum(d[:,None],1.e-14),((corners<=0.)|(corners>=1.))

class Solid:
    def __init__(self,part,m=1,kbulk=49.,kp=3000.,unit=1.2725054,edge='fixed',beta=.10,vol_log=False,socket_metal=False):
        self.pin_radius=0.0
        self.part=part;self.m=m;self.vol_log=vol_log
        self.x,self.q,self.fixed,self.cut,self.inside,self.w,self.begin,self.end,self.boundary=geometry(part,m,unit,edge,socket_metal)
        self.free=np.flatnonzero(~self.fixed.ravel());self.kp=kp;self.bulk=kbulk*(1-beta);self.local_bulk=kbulk*beta;self.unit=unit
        self.X=self.x[self.q]
        self.ndof=self.x.size
        dofs=(self.q[:,:,None]*2+np.arange(2)).reshape(-1,8)
        self.dofs=dofs;self.ii=np.repeat(dofs[:,:,None],8,axis=2).ravel();self.jj=np.repeat(dofs[:,None,:],8,axis=1).ravel()
        self.points=[];self.bound=np.flatnonzero(self.w>0)
        # Two integration points per edge, plus both nodes, on every exposed edge.
        a,b=self.boundary.T
        w=np.linalg.norm(self.x[b]-self.x[a],axis=1)*2*np.pi
        msk=(self.w[a]>0)|(self.w[b]>0)
        a,b,w=a[msk],b[msk],w[msk]
        n=len(w)
        alphas=np.array([0.,1/3,2/3,1.])
        values=np.stack([1-alphas,alphas],axis=1)
        T=coo_matrix((np.tile(values.ravel(),n),(np.repeat(np.arange(4*n),2),np.tile(np.column_stack([a,b]),4).ravel())),shape=(4*n,len(self.x))).tocsr()
        self.T=T
        self.cw=(np.repeat(w,4)*np.tile([1,3,3,1],n)/8.)*(T@self.x[:,0])
        from scipy.sparse import kron
        self.TT=kron(T,eye(2),format='csr')
        self.btidx=np.arange(8*n).reshape(-1,2)
        self.bi=np.repeat(self.btidx[:,:,None],2,axis=2).ravel()
        self.bj=np.repeat(self.btidx[:,None,:],2,axis=1).ravel()
        self.b_dof=self.bound[:,None]*2+np.arange(2)
        self.solid()
        from 自接触 import Self
        self.selfcontact=Self(self)
    def solid(self):
        sign=np.array([[-1.,-1.],[1.,-1.],[1.,1.],[-1.,1.]])
        for u,v in np.ndindex(3,3):
            uv=np.array([u-1.,v-1.])
            weight=[1.,4.,1.][u]*[1.,4.,1.][v]/9.
            a=(1+sign*uv)
            N=a.prod(1)*.25
            D=sign*a[:,::-1]*.25
            J=self.X.transpose(0,2,1)@D;det=np.linalg.det(J)
            assert det.min()>1.e-10
            grad=D@np.linalg.inv(J)
            radius=self.X[:,:,0]@N
            # Incremental nodal coordinates -> total F, components rr,rz,zr,zz,tt.
            M=np.zeros((len(det),5,8))
            M[:,0,0::2]=grad[:,:,0];M[:,1,0::2]=grad[:,:,1]
            M[:,2,1::2]=grad[:,:,0];M[:,3,1::2]=grad[:,:,1]
            M[:,4,0::2]=N/radius[:,None]
            self.points.append((M,det*weight*(2*np.pi)*radius))
        self.dv=sum(q[1] for q in self.points)
    def constitutive(self,p,hessian=True):
        U=(p-self.x).ravel()[self.dofs]
        Js=[];cache=[]
        for M,w in self.points:
            F=(M@U[:,:,None])[:,:,0]+[1.,0.,0.,1.,1.]
            a,b,c,d,e=F.T
            det=a*d-b*c
            J=e*det
            if J.min()<=0. or np.any(e<=0.):return np.inf,None,None,None
            Js.append(J)
            cache.append((M,w,F,J,det))
        avg=sum(w*j for (_,w),j in zip(self.points,Js))/self.dv
        value=.5*self.bulk*np.sum((avg-1)**2*self.dv)+.5*self.local_bulk*sum(w@((np.log(j) if self.vol_log else j-1)**2) for (_,w),j in zip(self.points,Js))
        if not hessian:
            for M,w,F,J,det in cache:value+=w@(.5*(np.sum(F*F,axis=1)-3.)-np.log(J))
            return value,None,None,None
        ge=np.zeros_like(U);he=np.zeros((len(U),8,8));mean_dj=np.zeros_like(U)
        for M,w,F,J,det in cache:
            a,b,c,d,e=F.T
            dJ=np.column_stack([d*e,-c*e,-b*e,a*e,det])
            hj=np.zeros((len(J),5,5));hj[:,0,3]=hj[:,3,0]=e;hj[:,1,2]=hj[:,2,1]=-e
            hj[:,:4,4]=np.c_[d,-c,-b,a];hj[:,4,:4]=hj[:,:4,4]
            local1=np.log(J)/J if self.vol_log else J-1.
            local2=(1.-np.log(J))/(J*J) if self.vol_log else np.ones_like(J)
            coeff=self.bulk*(avg-1)+self.local_bulk*local1-1./J
            energy=.5*(np.sum(F*F,axis=1)-3.)-np.log(J)
            value+=w@energy
            stress=F+coeff[:,None]*dJ
            tangent=np.eye(5)+dJ[:,:,None]*dJ[:,None,:]*(1./J[:,None,None]**2+self.local_bulk*local2[:,None,None])+coeff[:,None,None]*hj
            tr=M.transpose(0,2,1)*w[:,None,None]
            ge+=(tr@stress[:,:,None])[:,:,0]
            he+=tr@tangent@M
            mean_dj+=(tr@dJ[:,:,None])[:,:,0]
        he+=self.bulk*mean_dj[:,:,None]*mean_dj[:,None,:]/self.dv[:,None,None]
        return value,ge,he,np.array(Js)
    def eval(self,p,D,hessian=True):
        if p[:,0].min()<1.e-7:return np.inf,None,None,None
        E,g,H,Js=self.constitutive(p,hessian)
        if not np.isfinite(E):return np.inf,None,None,None
        U,dg,K,ds=self.selfcontact.evaluate(p,hessian)
        E+=U
        if not np.isfinite(E):return np.inf,None,None,None
        y=self.T@p
        dep,n,corner=closest(y,self.cut,self.inside,D)
        k=self.kp*self.cw
        E+=.5*np.dot(k,dep**2)
        # C only. First expand the free aperture, then retain unilateral
        # shaft contact. No axial clamp on rubber in the pin direction.
        if self.pin_radius:
            wall=np.maximum(0.,self.pin_radius-y[:,0])
            E+=.5*np.dot(k,wall**2)
        if not hessian:return E,None,None,None
        ext=dep[:,None]*k[:,None]*n
        if self.pin_radius:ext[:,0]+=wall*k
        grad=np.bincount(self.dofs.ravel(),weights=g.ravel(),minlength=self.ndof)
        grad-=self.TT.T@ext.ravel()
        h=n[:,:,None]*n[:,None,:]
        h[corner]=np.eye(2)
        h*= (k*(dep>0.))[:,None,None]
        if self.pin_radius:h[:,0,0]+=k*(wall>0.)
        base=coo_matrix((H.ravel(),(self.ii,self.jj)),shape=(self.ndof,)*2).tocsr()
        c=coo_matrix((h.ravel(),(self.bi,self.bj)),shape=(2*len(dep),)*2).tocsr()
        mat=base+self.TT.T@c@self.TT
        if dg is not None:
            grad+=dg;mat+=K
        stats=dict(inner_radius_mm=float(np.min(p[:,0])),self_gap_mm=ds,self_energy_Nmm=U,D_mm=D,energy_Nmm=E,force_N=float(ext[:,1].sum()),max_pen_mm=float(max(dep)),
                   mean_J=sum(float(w@j) for (_,w),j in zip(self.points,Js))/self.dv.sum(),min_J=float(Js.min()),max_J=float(Js.max()),
                   reaction_error_N=float(abs(grad[1::2][self.fixed[:,1]].sum()+ext[:,1].sum())),nodes_loaded=int(np.sum(dep>0)))
        if self.pin_radius:
            stats['pin_radial_pen_mm']=float(wall.max())
            stats['pin_radial_N']=float(np.sum(wall*k))
        return E,grad,mat,stats
    def solve(self,p,D,tol=4e-7,maxiter=115):
        p=p.copy();f=self.free;res=[]
        for it in range(maxiter):
            E,g,H,info=self.eval(p,D);r=g[f];err=np.max(np.abs(r))
            if err<tol:
                info.update(iter=it,residual_N=float(err));return p,info
            A=H[f][:,f].tocsc()
            # Damped Newton with energy line search, no artificial anchor constraints.
            shift=0.
            for damp in range(16):
                step=spsolve(A+shift*eye(len(f),format='csc'),-r)
                desc=float(r@step)
                if desc<0 and np.isfinite(step).all():
                    a=min(1.,.20/max(1.e-20,abs(step).max()))
                    for trial in range(24):
                        nxt=p.copy();nxt.ravel()[f]+=a*step
                        F=self.eval(nxt,D,False)[0]
                        if F<=E+1.e-4*desc*a+1.e-14*max(1.,E):break
                        a*=.5
                    else:a=0.
                    if a>1e-7:break
                shift=max(1.e-4,shift*10)
            else:break
            p=nxt;res.append((err,E,a))
        raise RuntimeError((self.part,D,err,res[-3:]))
    def run(self,nsteps,save=True,suffix=None):
        z=self.x.copy()
        dst=root/'构建/FEM'/(self.part+(suffix if suffix else '_g')+str(self.m));dst.mkdir(exist_ok=True,parents=True)
        check=[];history=[];t0=time.time()
        for i,D in enumerate(np.linspace(self.begin,self.end,nsteps+1)):
            z,a=self.solve(z,D)
            check.append(a);history.append(z.copy())
            if i%max(1,nsteps//8)==0 or i==nsteps:print(self.part,self.m,i,'F, Jmin, gap, residual',*[round(a[k],7) for k in ('force_N','min_J','max_pen_mm','residual_N')],a['iter'],round(time.time()-t0,2),flush=True)
        if save:
            (dst/'curve.json').write_text(json.dumps(check,indent=2))
            np.savez_compressed(dst/'field.npz',initial=self.x,coords=history,cells=self.q,trace=self.boundary)
        return check,history
if __name__=='__main__':
    for what in sys.argv[1].split(','):
        model=Solid(what,int(sys.argv[2]))
        print(what,'volume',model.dv.sum(),'nodes',len(model.x),flush=True)
        model.run(int(sys.argv[3]))

