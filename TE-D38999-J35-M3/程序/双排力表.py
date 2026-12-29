"""Kinematic envelope of two angularly staggered serrations against embossed flexible blades.
The blade translates tangentially at its end shelves. No spheres or one-way drive flags.
"""
from pathlib import Path
import sys,numpy as np,json,math
from scipy.interpolate import CubicSpline
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'模型'))
from te38999.detent import data,outline,L
root=data.parent;dest=data/'力学'
def field(tag='keeper4'):
    f=root/'构建/clip'/tag
    d=np.load(f/'field.npz');p=d['p'];W=d['u'];q=d['q']
    curve=np.loadtxt(f/'force.csv',delimiter=',',skiprows=1)
    assert np.array_equal(q,curve[:,0])or np.allclose(q,curve[:,0],atol=1.e-8)
    return p,W,q,curve
def one(tag,n,tooth_count=L['count'],recess=.0,ny=321):
    # Symmetric on the two sides of the dimple. Interpolate the loaded section
    # first, then solve for the smallest opening at every tangential coordinate.
    p,W,q,curve=field(tag)
    rng=np.linspace(-1.01,1.01,ny)
    xs=[];ys=[]
    for v in W:
        a=(v+p)[:len(p)//2]
        assert np.all(np.diff(a[:,1])>0)
        y=np.r_[-a[:0:-1,1],a[:,1]]
        grid=CubicSpline(y,np.r_[a[:0:-1,0],a[:,0]])
        xs.append(grid(rng)+recess)
        ys.append(CubicSpline(y,np.r_[-v[len(a)-1:0:-1,1],v[:len(a),1]])(rng))
    X=np.array(xs);Y=np.array(ys)
    assert np.min(np.diff(X,axis=0))>0.
    a=outline(0,tooth_count)
    sel=a[:,0]>(L['root']-1.5)
    t=np.arange(n)*2*math.pi/(tooth_count*n)
    rows=[];dist=[];contacts=[]
    for idx,u in enumerate(t):
        # In the rotating coordinate system, the fixed shell turns +u.
        c,s=math.cos(u),math.sin(u)
        v=a[sel]@np.array([[c,s],[-s,c]])
        x,y=v[np.argsort(v[:,1])].T
        assert min(y)<rng[0] and max(y)>rng[-1]
        g=np.interp(rng,y,x)
        apex=np.nonzero((abs(y)<1.009))[0]
        yy=np.r_[rng,y[apex]];xx=np.r_[g,x[apex]]
        # Include all polygon corners explicitly, not merely raster samples.
        k=np.clip(np.searchsorted(rng,y[apex])-1,0,len(rng)-2)
        w=(y[apex]-rng[k])/(rng[k+1]-rng[k])
        plane=np.column_stack([X,(1-w)*X[:,k]+w*X[:,k+1]])
        b=int(np.argmax((plane>=xx).all(axis=1)))
        if b==0:raise ValueError('blade opening outside FE interval')
        c0=(xx-plane[b-1])/(plane[b]-plane[b-1])
        j=int(c0.argmax());l=float(c0[j]);u0=q[b-1]+l*(q[b]-q[b-1]);dq=q[b]-q[b-1]
        dW=np.array([np.interp(yy[j],rng,np.diff(ar,axis=0)[b-1])/dq for ar in (X,Y)])
        # Correct the derivative at fixed spatial y to the derivative at fixed material point.
        slope=np.interp(yy[j],rng,np.gradient(X[b-1]*(1-l)+X[b]*l,rng))
        dW[0]+=slope*dW[1]
        rows.append(u0);contacts.append((xx[j],yy[j],*dW))
        dist.append(float(np.min((1-l)*plane[b-1]+l*plane[b]-xx)))
    rows=np.asarray(rows);xx,yy,W0,W1=np.asarray(contacts).T
    force=np.interp(rows,q,curve[:,1])
    gradient=(np.roll(rows,-1)-np.roll(rows,1))/(2*(t[1]-t[0]))
    # Work-conjugate derivative per radian. Slip of the material point over a fixed tooth.
    vx=yy+W0*gradient;vy=-xx+W1*gradient
    speed=np.hypot(vx,vy)
    a=(-vy*W0+vx*W1)/speed
    b=(vx*W0+vy*W1)/speed
    assert min(a)>.85
    return dict(t=t,d=rows,F=force,K=gradient,slip=speed,a=a,b=b,normal_error=max(abs(np.asarray(dist))),x=xx,y=yy)
def pair(m,mu=L['mu'],lag=.5,groups=3):
    n=len(m['d'])
    def twin(a):return groups*(a+np.roll(a,round(n*lag)))
    c=m['F'];f=mu*c*m['slip']
    k=twin(c*m['K']);fw=twin(f/(m['a']-mu*m['b']));bw=twin(f/(m['a']+mu*m['b']))
    return k,fw,bw
def summary(m,**kw):
    k,a,b=pair(m,**kw)
    def stats(v):return dict(min=float(v.min()),max=float(v.max()),mean=float(v.mean()),p95_p05=float(np.ptp(np.percentile(v,[5,95]))))
    return dict(resistance_tighten_Nmm=stats(a+k),resistance_loosen_Nmm=stats(b-k),elastic_Nmm=stats(k),
      min_load_one_N=float(min(m['F'])),max_load_one_N=float(max(m['F'])),
      min_lift_mm=float(min(m['d'])),max_lift_mm=float(max(m['d'])),closure_error_mm=m['normal_error'],
      min_axial_projection=float(min(m['a'])),max_tangent_coord_mm=float(max(abs(m['y']))))
def publish():
    records={}
    for key,n,ny in [('keeper2',512,257),('keeper3',1024,321),('roller2',1024,321),('keeper4',2048,449),('keeper4',4096,769)]:
        m=one(key,n,ny=ny)
        report=summary(m);records[key+'_'+str(n)]=report
        print(key,n,'d',round(min(m['d']),5),round(max(m['d']),5),'T',report['resistance_tighten_Nmm'],flush=True)
        assert abs(report['elastic_Nmm']['mean'])<1.e-3
        if key=='keeper4':
            k,a,b=pair(m)
            arr=np.c_[m['t'],m['d'],np.roll(m['d'],n//2),k,a,b,m['F'],np.roll(m['F'],n//2),m['K'],m['slip'],m['a'],m['b']]
            np.savetxt(dest/'ratchet.csv',np.vstack([arr,[2*math.pi/L['count'],*arr[0,1:]]]),
             header='clockwise_rad,opening_1_mm,opening_2_mm,dU_dtheta_Nmm,slip_tight_Nmm,slip_loose_Nmm,leaf_A_N,leaf_B_N,deriv_mm_per_rad,travel_mm_per_rad,normal_factor,tangent_factor',fmt='%.12g',comments='',delimiter=',')
    for lag in (0.,.25,.45,.5):records['lag_'+str(lag)]=summary(m,lag=lag)
    for mu in (.08,.12,.20,.30):records['mu_'+str(mu)]=summary(m,mu=mu)
    for nt in (42,48,60):records['teeth_'+str(nt)]=summary(one('keeper4',1024,tooth_count=nt))
    for shift in (-.035,.035):records['height_shift_'+str(shift)]=summary(one('keeper4',1024,recess=shift))
    (root/'验证/力学/双排阻矩.json').write_text(json.dumps(records,indent=2))
    # Compact the entire FE midplane for the CAD and replay, not two independent position commands.
    p,v,q,curve=field()
    yy=np.c_[np.repeat(q,len(p)),np.tile(p,(len(q),1)),v.reshape(-1,2)]
    np.savetxt(dest/'blade.csv',yy,delimiter=',',header='opening_mm,x_mm,y_mm,ux_mm,uy_mm',comments='',fmt='%.10g')
    np.savetxt(dest/'blade_force.csv',curve,delimiter=',',comments='',header='centre_mm,radial_N,residual_N',fmt='%.12g')
if __name__=='__main__':publish()
