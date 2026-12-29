"""Independently section the actual M2 runtime mesh at polar rays. Find a
pitch diameter by the equal width of tooth and gap, without assuming it from
the major and minor diameters. Read R1 flank samples from STEP independently."""
from 检具接口 import *
from 双向核验 import dump
from scipy.spatial.distance import cdist
from scipy.optimize import least_squares,brentq
import re,csv
def meshes():
    with (M/'finish/socket.bin').open('rb') as f:
        for i in [0,1]:
            n,t=np.fromfile(f,'<i4',2)
            v=np.fromfile(f,'<f8',3*n).reshape(-1,3)
            faces=np.fromfile(f,'<i4',3*t).reshape(-1,3)
            yield v,faces
        assert not f.read(1)
P=2.54
def section(v,t,outer):
    # Plane/triangle intersection in a work band away from the two end cuts.
    zmin,zmax=((-7.85,-2.25)if outer else(-13.85,-7.28))
    A=v[t]
    tilt=np.linspace(0,2*np.pi,240,endpoint=False)+.000314159265
    centre=A[:,:,:2].mean(1)
    size=np.linalg.norm(A[:,:,:2]-centre[:,None,:],axis=-1).max(1)
    rows=[]
    for angle in tilt:
        u=np.array([np.cos(angle),np.sin(angle)])
        n=np.array([-u[1],u[0]])
        mask=(abs(centre@n)<=size+1e-10)&(centre@u>0)
        pts=A[mask];D=pts[:,:,:2]@n
        cross=(D.max(1)>0)&(D.min(1)<0)
        pts,D=pts[cross],D[cross]
        i,j=np.where(D*np.roll(D,-1,axis=1)<0)
        k=(j+1)%3
        section=pts[i,j,:]+(pts[i,k,:]-pts[i,j,:])*(D[i,j]/(D[i,j]-D[i,k]))[:,None]
        z=section[:,2].reshape(-1,2);r=(section[:,:2]@u).reshape(-1,2)
        def intercept(R):
            sel=(r.min(1)<R)&(r.max(1)>=R)
            a,b=r[sel].T; c,d=z[sel].T
            z0=c+(d-c)*(R-a)/(b-a)
            ok=(z0>zmin)&(z0<zmax)
            order=np.argsort(z0[ok])
            return z0[ok][order],((b-a)*(d-c)>0)[ok][order]
        def width(R):
            hit,sgn=intercept(R)
            if len(hit)<3 or not np.all(sgn[:-1]!=sgn[1:]):raise ValueError((angle,R,hit,sgn))
            # Adjacent crossings bounding the exterior excursion r(z)>R.
            return np.median(np.diff(hit)[sgn[:-1]])-P/2
        span=(19.75,20.35) if outer else (20.09,20.63)
        R=brentq(width,*span,xtol=1.e-10)
        hit,sgn=intercept(R)
        pitch=np.median(hit[2:]-hit[:-2])
        phi=np.angle(np.mean(np.exp(2j*np.pi*hit[sgn]/P)))
        rows.append((angle,2.*R,pitch,phi))
    a,D,pp,phi=np.array(rows).T
    lead=np.polyfit(a,np.unwrap(phi),1)[0]*P
    return rows,dict(截面数=len(a),中径最小mm=D.min(),中径中位mm=np.median(D),中径最大mm=D.max(),
                   螺距中位mm=np.median(pp),导程绝对值mm=abs(lead),头数=round(abs(lead)/np.median(pp)))
def flank(points,outer):
    # Fit both sides with free pitch radius, phase, and angle. No use of
    # tooth diameter limits in the fit. Inspect actual non-clipped vertices.
    x,y,z=points.T;theta=np.arctan2(y,x);r=np.hypot(x,y)
    zmin,zmax=(-7.75,-2.25) if outer else ((-13.7,-7.45) if np.median(z)<0 else (7.5,13.6))
    q=(z>zmin)&(z<zmax)
    lo,hi=np.min(r[q]),np.max(r[q])
    if outer:lo=max(19.5,lo)
    keep=q&(r>lo+.08)&(r<hi-.08)
    if keep.sum()<20:raise RuntimeError(keep.sum())
    z,r,theta=z[keep],r[keep],theta[keep]
    def residual(p):
        phase,lead,rp,slope=p
        u=(z-lead*theta/(2*np.pi)-phase+P/2)%P-P/2
        return rp+slope*(P/4-abs(u))-r
    def fit_sense(sign):
        u=z-sign*7.62*theta/(2*np.pi)
        phase=np.angle(((r-r.mean())*np.exp(2j*np.pi*u/P)).mean())*P/(2*np.pi)
        return least_squares(residual,(phase,sign*7.62,(hi+lo)/2,np.sqrt(3)),loss='soft_l1',f_scale=.002)
    k=min((fit_sense(1),fit_sense(-1)),key=lambda f:f.cost)
    return dict(点数=int(keep.sum()),拟合中径mm=2*k.x[2],导程绝对值mm=abs(k.x[1]),齿形夹角度=180-2*np.degrees(np.arctan(k.x[3])),
                径向误差95um=np.percentile(abs(k.fun),95)*1e3)
def pin_validation():
    doc=R/'J599实物逼近/资料'
    pages=(doc/'D1560.txt').read_text().split('\f')
    xy={}
    for page in pages[158:161]:
        for i,x,y in re.findall(r'(\d{1,3})\s+([+\-]?\.\d+)\s*\([\d.]+\)\s*([+\-]?\.\d+)\s*\([\d.]+\)',page):
            assert int(i) not in xy
            xy[int(i)]=[float(x),float(y)]
    assert sorted(xy)==list(range(1,129))
    n=np.array([xy[i] for i in sorted(xy)])*[-25.4,25.4]
    h=(M/'finish/points.hpp').read_text().split('axes[128][2]={')[1].split('};')[0]
    m=np.array([list(map(float,t.split(',')))for t in re.findall(r'\{([^}]+)\}',h)])
    j=np.loadtxt(J/'contacts.csv',delimiter=',',skiprows=1,usecols=(3,4))
    d=cdist(n,m);assert len(set(d.argmin(1)))==len(n)==len(j)==len(m)==128
    assert (d.min(1)<1e-6).all() and np.max(abs(j-n))<1e-6
    with (R/'J599照片比对/图3插座孔位核对.csv').open(encoding='utf-8-sig')as f:photo=list(csv.reader(f))[1:]
    meas=np.array(photo,float)
    assert len(photo)==128 and np.max(abs(meas[:,1:3]-j))<1e-5
    return {'针位':len(n),'M2误差mm':d.min(1).max(),'R1误差mm':np.abs(n-j).max(),'之前照片孔位对应数':len(meas),'原照片孔中心留组复投影中位像素':np.median(meas[:,-1]),'原照片孔中心留组复投影最大像素':meas[:,-1].max()}
if __name__=='__main__':
    parts={};rows=[]
    for i,(v,t) in enumerate(meshes()):
        outer=(i==0)
        name='BB外牙' if outer else 'DD内牙'
        low,high=np.array([1.579,1.589]if outer else[1.591,1.603])*25.4
        cuts,fit=section(v,t,outer)
        step=flank(np.load(TEMP/('Tooth_'+('external'if outer else'internal')+'.npy')),outer)
        parts[name]=dict(参考中径区间mm=[low,high],M2=fit,R1_STEP=step,M2截面在范围内=sum(int(low<=k[1]<=high) for k in cuts),R1中径在范围内=bool(low<=step['拟合中径mm']<=high))
        print(name,parts[name],flush=True)
        rows += [dict(螺纹=name,角度deg=np.degrees(a),中径mm=d,螺距mm=p,在BB或DD区间内=int(low<=d<=high))for a,d,p,_ in cuts]
    dump(DATA/'牙面截面.csv',rows)
    parts['孔位']=pin_validation();print(parts['孔位'])
    (DATA/'螺纹与孔位.json').write_text(json.dumps(parts,ensure_ascii=False,indent=2,default=lambda x:x.item())+'\n')
