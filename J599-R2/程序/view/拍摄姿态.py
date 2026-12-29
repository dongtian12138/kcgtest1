"""Build comparison cameras from measured apertures and the side-view bundle.
The output is a camera transform only. The model and the original photographs stay independent.
"""
from 孔阵读回 import *
from 侧照标定 import recover,names,parts,M
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
def mat(R,t):
    v=np.eye(4);v[:3,:3]=R;v[:3,3]=t;return v
def spin(a):return mat(Rotation.from_euler('z',a,degrees=True).as_matrix(),[0,0,0])
def move(z):return mat(np.eye(3),[0,0,z])
def local(g,x,y,r=29):
    i,j=round(x),round(y);a=g[j-r:j+r+1,i-r:i+r+1]
    v=cv2.GaussianBlur(a,(0,0),4.)
    j0,i0=np.unravel_index(v.argmin(),v.shape)
    return [i0+i-r,j0+j-r]
def centers(im,m,r):
    g=im.mean(2).astype('f')
    for _ in range(4):
        p=np.array([local(g,x,y,r)for x,y in project(X,m)],float)
        m,_=cv2.findHomography(X,p,cv2.RANSAC,8.)
    print('centers',len(np.unique(p,axis=0)),np.round(np.percentile(np.linalg.norm(p-project(X,m),axis=1),[50,95,100]),2))
    return p
def endface(p,z,size,f):
    # Fit an ordinary camera with equal focal lengths. Differences from an
    # unconstrained planar fit retain the effects of lens distortion.
    a=np.c_[X,np.full(len(X),z)];K=np.array([[f,0.,size[0]/2],[0.,f,size[1]/2],[0.,0.,1.]])
    ok,R,t=cv2.solvePnP(a,np.array(p,'f8'),K,None,flags=cv2.SOLVEPNP_ITERATIVE)
    assert ok
    def fun(x):
        P=(a@cv2.Rodrigues(x[:3])[0].T+x[3:])@K.T
        return (P[:,:2]/P[:,2:]-p).ravel()
    r=least_squares(fun,np.r_[R.ravel(),t.ravel()],loss='soft_l1',f_scale=2.0)
    err=np.linalg.norm(fun(r.x).reshape(-1,2),axis=1)
    A=mat(cv2.Rodrigues(r.x[:3])[0],r.x[3:])
    print('frame',z,'depth',r.x[-1].round(2),'pixel errors',np.round(np.percentile(err,[50,95,100]),3))
    return A
def side(cam,n,d):
    off,f,o,A,B,C=cam
    trans=15.-d if n!=6 else -12.
    if n<5:return mat(np.column_stack([C,-B,-A]),o+trans*A)
    swap=np.eye(3)[[1,0,2],:]
    return mat(swap@np.column_stack([C,B,-A]),swap@(o+trans*A))
def result():
    fit=json.loads((H/'验证/图像/方盘棱角.json').read_text())['registration']
    v,cs=parts(np.r_[[fit['fit'][k]for k in names],np.array([fit['poses'][str(k)]for k in M]).flatten()])
    focus=v[-2];out=[]
    def add(i,W,nut,plug,seat):
        def conv(x):
            if x is None:return None
            assert abs(np.linalg.det(x[:3,:3])-1)<1e-5
            return x.round(9).tolist()
        out.append(dict(number=i,w=W[0],h=W[1],f=v[-1]if i==5 else focus,angle=nut,plug=conv(plug),socket=conv(seat)))
    for n in (1,2,3,4,5,6):
        im=read(n);W=im.shape[1::-1]
        if n in (1,4):
            m=np.load(Path(os.environ['T'])/'fit'/f'rear{n}.npz')
            p=np.zeros_like(X);p[m['ix']]=m['pts'][m['jx']]
            loc=endface(p,(-30.72 if n==1 else 30.31),W,focus)
            add(n,W,0.,None if n==1 else loc,loc if n==1 else None)
        if n in (2,3):
            D=v[19 if n==2 else 20];origin=side(cs[n],n,D)@spin(fit["angle3"]+(-135. if n==2 else 0.))
            # Both photos have the same clocking up to a wide-slot interval.
            from j599.gauge import Clearance
            from j599.helix import h
            g=Clearance();contact=120+np.rad2deg((D-g.intervals(0)[2][1])/h)
            ang=np.clip(96.,contact-np.rad2deg(g.backlash/h),contact)
            assert g.signed(D,np.deg2rad(ang))>=-1.e-8
            add(n,W,ang,origin@move(-D),origin)
        if n==5:
            add(n,W,23.98,side(cs[5],5,0.),side(cs[6],6,0.)@spin(fit["angle5"]))
        if n==6:
            lower=centers(im,np.array([[36,-1.,1149.],[-1.3,-36.,2614.],[0.,0.,1.]]),29)
            upper=centers(im,np.array([[7.2,-33.,1150.],[-32.,-6.7,762.],[0,0,1.]]),33)
            add(n,W,0.,endface(upper,30.31,W,focus),endface(lower,-.7366,W,focus))
    return out
if __name__=='__main__':
    dest=H/'构建/比对';dest.mkdir(exist_ok=True)
    (dest/'姿态.json').write_text(json.dumps(result(),indent=2))
