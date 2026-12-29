"""Independent aperture segmentation and planar registration of the two rear faces."""
from pathlib import Path
import os,csv,json
import cv2,numpy as np
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
cv2.setNumThreads(1)
H=Path(__file__).resolve().parents[1]
private=Path(os.environ.get('J599_LOCAL_PHOTOS',H.parent/'样件原图'))
X=np.loadtxt(H/'模型/contacts.csv',delimiter=',',skiprows=1,usecols=(3,4))
def read(n):
    return cv2.imread(str(private/f'{n}.jpg'))
def redoc(n):
    im=read(n)
    c0=(1295,2108) if n==1 else (1980,1236)
    scale=32.7 if n==1 else 35.4
    x,y=c0
    rgb=im[y-660:y+660,x-660:x+660,::-1].astype('f')
    r,g,b=rgb.transpose(2,0,1)
    yy,xx=np.ogrid[-660:660,-660:660];dist=np.hypot(xx,yy)
    a=(g-r>42)&(g-b>25)&(g>120)&(dist<610)
    p=cv2.findNonZero(a.astype(np.uint8)).reshape(-1,2)
    h=cv2.convexHull(p);measure=cv2.fitEllipse(h)
    (cx,cy),(da,db),ang=measure
    q=np.stack((xx+660-cx+0*yy,yy+660-cy+0*xx))
    k=np.deg2rad(ang)
    r0=np.hypot((q[0]*np.cos(k)+q[1]*np.sin(k))/(da/2.),(q[1]*np.cos(k)-q[0]*np.sin(k))/(db/2.))
    score=cv2.GaussianBlur(g,(29,29),6)
    blobs=[]
    for threshold in (105,125,145,160,175,185,195,205):
        mask=((score<threshold)&(r0<.96)).astype('uint8')
        _,_,st,cs=cv2.connectedComponentsWithStats(mask,8)
        u,v,w,h,A=st.T
        ok=(A>55)&(A<2950)&(w>9)&(h>9)&(w<64)&(h<64)&(A/(w*h)>.46)&(w/h<1.6)&(h/w<1.6)
        blobs.append(cs[ok])
    counts=[len(i) for i in blobs]
    pts=max(blobs,key=lambda a:len(a))
    return im,pts+np.array(c0)-660,np.array([cx,cy])+np.array(c0)-660,(da,db,ang),counts,rgb
def project(p,Q):
    a=np.column_stack([p,np.ones(len(p))])@Q.T
    return a[:,:2]/a[:,2:]
def solve(n,pts,ctr,e,flip):
    da,db,a=e
    k=np.deg2rad(a);rot=np.array([[np.cos(k),-np.sin(k)],[np.sin(k),np.cos(k)]])
    L=rot@np.diag([da,db])@rot.T/31.66
    pool=[]
    for alpha in np.arange(-8.,8.1,.5):
        ph=np.deg2rad(alpha)
        az=L@np.array([[np.cos(ph),-np.sin(ph)],[np.sin(ph),np.cos(ph)]])@np.diag([1 if n==1 else -1,flip])
        h=np.eye(3);h[:2,:2]=az;h[:2,2]=ctr
        for threshold in (32.,27.,22.,16.,12.,10.):
            d=cdist(project(X,h),pts);i,j=linear_sum_assignment(d)
            ok=d[i,j]<threshold; i=i[ok];j=j[ok]
            if len(i)<20:break
            h=cv2.findHomography(X[i],pts[j],0)[0]
        d=cdist(project(X,h),pts);i,j=linear_sum_assignment(d);ix=d[i,j]<10
        pool.append((int(ix.sum()),float(np.median(d[i,j])),alpha,h,i[ix],j[ix]))
    a=sorted(pool,key=lambda t:(-t[0],t[1]))[0]
    return a
def rim(im,h):
    # Map inverse projection through a circle centred on the array.
    # Teeth are counted from the azimuthal repeat of the raw luminance.
    ph=np.arange(3600)*np.pi/1800
    rh=np.linspace(16.,18.35,37)
    P=(rh[:,None,None]*np.column_stack([np.cos(ph),np.sin(ph)])[None,:,:]).reshape(-1,2)
    uv=np.round(project(P,h)).astype(int)
    samples=im[uv[:,1],uv[:,0],:].mean(1).reshape(-1,len(ph))
    tr=samples-gaussian_filter1d(samples,55.,axis=1,mode='wrap')
    y=abs(np.fft.rfft(tr,axis=1))
    energy=y.mean(0)
    ids=np.argsort(-energy[25:81])[:7]+25
    return list(zip(ids,energy[ids].round(1)))
def work(n):
    im,pts,ctr,e,c,rgb=redoc(n)
    print('shot',n,'features',c,'circle',ctr,e)
    for k in [1,-1]:
        nr,err,ang,h,i,j=solve(n,pts,ctr,e,k)
        print(k,nr,round(err,3),ang,'h',np.round(h,5).tolist(),'miss', (np.delete(np.arange(128),i)+1)[:15])
        print('rear fft',rim(im,h))
        if k==1:
            np.savez(Path(os.environ['T'])/'fit'/f'rear{n}.npz',h=h,pts=pts,ix=i,jx=j,edges=e,ctr=ctr)
if __name__=='__main__':
    for n in (1,4):work(n)
