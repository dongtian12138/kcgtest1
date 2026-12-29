"""Fit and cross-check the rear aperture arrays from two independent photographs."""
from 孔阵读回 import *
from scipy.ndimage import map_coordinates
from scipy.optimize import minimize
def pix(im,p,h):
    xy=project(p.reshape(-1,2),h)
    p0=xy[:,::-1]
    bc=[map_coordinates(im[:,:,k].astype('f'),p0.T,order=1).reshape(p.shape[:-1])for k in range(3)]
    return np.stack(bc,axis=-1)
def fourier(im,h):
    # Allow small centering errors between end teeth and the molded grommet.
    # Angle and position are evaluated in the part plane, not the photo axes.
    ph=np.arange(1440)*np.pi/720
    q=np.arange(16.,18.2,.075)
    unit=np.stack([np.cos(ph),np.sin(ph)],1)
    T=q[:,None,None]*unit[None,:,:]
    mono=im.mean(2).astype('f')
    def energy(p):
        xy=project(T.reshape(-1,2)+p,h)
        y=map_coordinates(mono,xy[:,::-1].T,order=1).reshape(T.shape[:2])
        y-=gaussian_filter1d(y,32.,axis=1,mode='wrap')
        return np.abs(np.fft.rfft(y,axis=1)).mean(axis=0)
    P=np.array([(x,y) for x in np.arange(-.8,.801,.20)for y in np.arange(-.8,.801,.20)])
    M=np.array([energy(p)[25:71]for p in P])
    score=M.max(axis=0)
    rows=[]
    for ix in np.argsort(-score)[:6]:
        i=int(ix)+25
        r=minimize(lambda p:-energy(p)[i],P[M[:,ix].argmax()],bounds=[(-1.,1.)]*2,method='Nelder-Mead',options={'xatol':.001,'fatol':.5})
        rows.append(dict(repeat=i,amplitude_px=round(-r.fun/720,3),center_correction_mm=r.x.round(4).tolist()))
    return sorted(rows,key=lambda a:-a['amplitude_px'])
def radial(im,h):
    ph=np.arange(64)*np.pi/32
    q=np.arange(0,1.22,.02)
    T=X[:,None,None,:]+np.stack([np.cos(ph),np.sin(ph)],1)[None,None,:,:]*q[None,:,None,None]
    a=pix(im,T,h);avg=np.median(a,axis=(0,2))
    # White printing is sparse, hence the median.
    return [[float(x),*map(float,v.round(2))] for x,v in zip(q,avg)]
def plate(im,h,i):
    # Projection residual on interleaved subsets. No affine correction specific to a row.
    p=np.load(Path(os.environ['T'])/'fit'/f'rear{i}.npz')
    match=np.zeros_like(X)
    match[p['ix']]=p['pts'][p['jx']]
    assert len(np.unique(p['jx']))==len(X)
    err=np.linalg.norm(project(X,h)-match,axis=1)
    independent=np.zeros(len(X))
    for k in range(8):
        test=(np.arange(len(X))%8)==k
        M=cv2.findHomography(X[~test],match[~test],0)[0]
        independent[test]=np.linalg.norm(project(X[test],M)-match[test],axis=1)
    rad=np.linalg.norm(project(match,np.linalg.inv(h))-X,axis=1)
    path=H/'验证/图像'
    with (path/f'照片{i}孔中心.csv').open('w',encoding='utf-8-sig')as fp:
        w=csv.writer(fp,lineterminator='\n')
        w.writerow(['孔号','理论Xmm','理论Ymm','横坐标px','纵坐标px','同平面残差px','留出组复投影px','反算平面残差mm'])
        for j,row in enumerate(np.c_[X,match,err,independent,rad]):w.writerow([j+1,*row.round(5)])
    with (path/f'照片{i}孔口径向.csv').open('w',encoding='utf-8-sig')as fp:
        w=csv.writer(fp,lineterminator='\n');w.writerow(['r_mm','B','G','R']);w.writerows(radial(im,h))
    return {'孔位':len(X),'中位像素':np.median(err),'留组像素分位50_95_100':np.percentile(independent,[50,95,100]).tolist(),'反算平面误差mm分位50_95_100':np.percentile(rad,[50,95,100]).tolist(),'尾端齿频':fourier(im,h)}
def main():
    result={}
    for n in (1,4):
        im=read(n)
        h=np.load(Path(os.environ['T'])/'fit'/f'rear{n}.npz')['h']
        s=plate(im,h,n);result[str(n)]=s;print(n,s,flush=True)
    (H/'验证/图像/端面证据.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
