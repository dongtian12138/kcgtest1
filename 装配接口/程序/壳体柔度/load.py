"""Tangent compliance of the two full aluminium shells. No actuator or motion."""
import numpy as np,json,sys,time,gc
from pathlib import Path
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu
E=68900.;nu=.33
def matrix(p,e):
    a=p[e];dx=a[:,1:]-a[:,0,None,:];vol=np.linalg.det(dx)/6.;assert min(vol)>0
    D=np.linalg.inv(dx).transpose(0,2,1)
    g=np.concatenate((-D.sum(1,keepdims=True),D),axis=1)
    L=E*nu/((1+nu)*(1-2*nu));G=E/(2*(1+nu))
    H=L*np.einsum('eai,ebj->eaibj',g,g)+G*np.einsum('eaj,ebi->eaibj',g,g)
    q=G*np.einsum('eai,ebi->eab',g,g)
    for k in range(3):H[:,:,k,:,k]+=q
    H*=vol[:,None,None,None,None]
    ix=(e[:,:,None]*3+np.arange(3)).reshape(len(e),12).astype('i4')
    K=coo_matrix((H.ravel(),(np.repeat(ix,12),np.tile(ix,(1,12)).ravel())),shape=(3*len(p),)*2).tocsc()
    return K
def boundaries(k,p,fixture,te=False):
    radius=np.linalg.norm(p[:,:2],axis=1);z=p[:,2]
    if k.startswith('S'):
        fixed=(np.linalg.norm(abs(p[:,:2])-(18.25625 if te else 18.2575),axis=1)<3.5)&(z< (-19.68 if te else -19.97))
        if fixture=='guided':fixed|=(np.linalg.norm(p-[-10.6941,14.4409,-8.2379],axis=1)<2.)&(radius<18.15)
        if fixture=='backed':fixed|=(radius<18.05)&(z<-.3)
    else:
        patches=np.array([[-10.3433,-21.3771,15.8795],[-17.2093,15.7933,17.2214],[21.502,10.0814,15.8795]])
        fixed=(np.linalg.norm(p[:,None,:]-patches,axis=2).min(1)<2.)&(radius>=22.15)
        if fixture=='guided':
            # TE uses the keeper abutment at 15.115, S3 the lip at 15.95-16.80.
            if te:fixed|=(radius<21.49)&(abs(z-15.115)<.002)
            else:fixed|=(radius<19.35)&(z>15.94)&(z<16.81)
        if fixture=='backed':fixed|=(radius>=22.15)&(z>5.88)&(z<17.81)
    assert fixed.sum()>10
    return fixed
def traction(p,f,site,direction,sigma):
    Q=p[f];area=.5*np.cross(Q[:,1]-Q[:,0],Q[:,2]-Q[:,0])
    s=-area@direction;normal=np.maximum(s,0.)
    w=np.bincount(f.ravel(),weights=np.repeat(normal/3.,3),minlength=len(p))
    y=np.linalg.norm(p-site,axis=1);w*=np.exp(-.5*(y/sigma)**2)
    w[y>3*sigma]=0.
    w/=w.sum()
    assert 0<max(w)<.5 and np.count_nonzero(w)>=4
    return w
def solve(d,k):
    g=np.load(d/(k+'.npz'));p=g['p'];f=g['f'];e=g['e'].astype('i4')
    info=json.loads(Path(__file__).with_name('contacts.json').read_text())
    F=[];nodes=[];radii=(.15,.30,.60)
    for w in radii:
        for m in info:
            pt,axis=map(np.array,m[k]);weight=traction(p,f,pt,axis,w)
            vec=(weight[:,None]*axis).ravel()
            F.append(vec);nodes.append(int((weight>0.).sum()))
    F=np.stack(F,1)
    t=time.monotonic();K=matrix(p,e);out={}
    assert (abs(K-K.T).max()/abs(K).max())<1.e-12
    for fixture in ['remote','guided','backed']:
        start=time.monotonic()
        block=boundaries(k,p,fixture,te=bool(g.get('te',False)));free=~np.repeat(block,3)
        assert abs(F[~free]).sum()<1.e-10
        A=K[free,:][:,free];P=F[free]
        decomp=splu(A,permc_spec='MMD_AT_PLUS_A',diag_pivot_thresh=0.,options={'SymmetricMode':True})
        U=decomp.solve(P)
        residual=float(abs(A@U-P).max());M=P.T@U
        assert np.min(np.linalg.eigvalsh(M))>0 and np.allclose(M,M.T) and residual<1.e-6
        values=[M[j:j+2,j:j+2].tolist()for j in range(0,6,2)]
        print(k,fixture,'NDOF',A.shape[0],'nnz',decomp.nnz,'time',round(time.monotonic()-start,1),'radial stiffness',np.round(1/M.diagonal()[1::2],1),'axial',np.round(1/M.diagonal()[::2],1),residual,flush=True)
        out[fixture]=dict(n=int(np.count_nonzero(block)),compliance_mm_N=values,max_residual_N=residual,asymmetry_mm_N=float(abs(M-M.T).max()))
        if fixture=='guided':np.savez_compressed(d/(k+'_check.npz'),p=p,e=e,load=F[:,3].reshape(-1,3),fixed=block)
        del U,decomp,A,P;gc.collect()
    summary=dict(E_MPa=E,nu=nu,nodes=len(p),elements=len(e),radii_mm=radii,loaded_nodes=nodes,
        quality_min=float(g['quality'].min()),quality_lt_001=int((g['quality']<.01).sum()),
        results=out)
    (d/(k+'.json')).write_text(json.dumps(summary,indent=2))
if __name__=='__main__':solve(Path(sys.argv[1]),sys.argv[2])
