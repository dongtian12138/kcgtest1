"""Compare physical ring sectors with image-space spacing across three views."""
from 侧照标定 import *
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
# image n, image x sampled, three successive recess middle locations,
# contour intervals, brightness samples over uncontaminated areas
views=[
(2,1600,[(702,849),(1310,1564),(1957,2074)],[(605,698),(860,1299),(1580,1945)]),
(3,1550,[(550,701),(1097,1326),(1665,1759)],[(466,545),(707,1083),(1347,1658)]),
(5,838,[(371,413),(552,649),(838,916)],[(465,532),(650,829),(917,951)])]
def angle(cam,R,x,yy):
    # Recover unwrapped cylinder angle by ray/circle intersection.
    off,f,ori,A,B,C=cam
    yy=np.asarray(yy)
    d=np.column_stack([np.broadcast_to(x,yy.shape)-off[0],yy-off[1],np.full_like(yy,f,dtype=float)])
    u=d@B;w=d@C;p=ori@B;q=ori@C
    aa=u*u+w*w;bb=u*p+w*q;cc=p*p+q*q-R*R
    L=(bb-np.sqrt(np.maximum(0,bb*bb-aa*cc)))/aa
    return np.arctan2(u*L-p,w*L-q)
def centered(cam,r,x,w):
    q=angle(cam,r,x,np.ravel(w)).reshape(-1,2)
    return q.mean(1),np.diff(q).ravel()
def evaluate(X,n,detail=False):
    v,cams=parts(X);rows=[];errors=[]
    for i,x,intervals,roi in views:
        c,w=centered(cams[i],v[0],x,intervals)
        residual=np.rad2deg(np.diff(c))-360./n
        rows.append([i,np.round(np.rad2deg(c),4).tolist(),np.round(np.rad2deg(w),4).tolist(),np.round(residual,4).tolist()])
        # centre of right and left edges has uncertainty due to cutter end and highlights.
        errors.extend(residual/([.63,.98] if i<5 else [2.0,.80]))
    if detail:return rows
    return np.r_[err(X),errors]
def init():
    r=json.loads((out/'侧照拟合.json').read_text())
    return np.r_[[r['fit'][n]for n in names],np.array([r['poses'][str(n)] for n in M]).flatten()]
def measure(X):
    from 孔阵读回 import read
    v,cams=parts(X);rows=[]
    for n,x,intervals,roi in views:
        a=read(n).mean(2)
        if n==5:a=a.T
        r=330 if n==5 else 700
        L=round(r*.072)
        sel=np.concatenate([np.arange(u,w) for u,w in roi])
        s=a[:,x-L:x+L].copy()
        t=gaussian_filter1d(s,.002*r,axis=0)-gaussian_filter1d(s,.016*r,axis=0)
        t/=np.sqrt(gaussian_filter1d(t*t,.03*r,axis=0)+36)
        k=np.arange(120,229,.05);seq=[]
        for j in range(3,2*L-2,5):
            p=angle(cams[n],v[0],x+j-L,sel)
            series=t[sel,j-2:j+3].mean(1)
            F=np.exp(1j*np.outer(k,p))@series;seq.append(np.abs(F)/len(p))
        ff=np.median(np.array(seq),axis=0)
        ids=find_peaks(ff)[0];m=ids[np.argsort(-ff[ids])[:3]]
        rows.append(dict(photo=n,strongest=np.round(k[m],2).tolist(),scores=ff[m].round(3).tolist()))
    return rows
def run():
    x=init();results={}
    for n in (7,8,9,10):
        fit=least_squares(lambda q:evaluate(q,n),x,loss='soft_l1',x_scale='jac',max_nfev=85,ftol=3.e-7)
        v,cams=parts(fit.x)
        coeff=dict(cost=round(fit.cost,3),fit={k:round(float(a),6)for k,a in zip(names,v)},poses={n:r.tolist()for n,r in zip(M,fit.x[len(names):].reshape(-1,5))},intervals=evaluate(fit.x,n,True),freq=measure(fit.x)if n in (8,9) else None)
        results[n]=coeff
        print(n,fit.cost,v[-2:],coeff['intervals'],coeff['freq'],flush=True)
    (out/'外圈槽数比较.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':run()
