"""Socket mating face on the additional photograph, independent of the rear views.
Fiducial registration uses dark centers, not metallic-contact classification.
"""
from 孔阵读回 import *
from scipy.ndimage import map_coordinates
def run():
    im=read(6)
    if im is None:raise FileNotFoundError('photo 6')
    g=im.mean(2).astype('f')
    def local(x,y,r=29):
        i,j=round(x),round(y);a=g[j-r:j+r+1,i-r:i+r+1]
        v=cv2.GaussianBlur(a,(0,0),4.)
        v0,u0=np.unravel_index(v.argmin(),v.shape)
        return [u0+i-r,v0+j-r]
    m=np.array([[36,-1.,1149.],[-1.3,-36,2614.],[0.,0.,1.]])
    for _ in range(3):
        p=np.array([local(x,y) for x,y in project(X,m)],float)
        m,ix=cv2.findHomography(X,p,cv2.RANSAC,6.)
    errors=np.empty(128)
    for i in range(8):
        mask=np.arange(128)%8==i
        z=cv2.findHomography(X[~mask],p[~mask],0)[0]
        errors[mask]=np.linalg.norm(project(X[mask],z)-p[mask],axis=1)
    assert len(np.unique(p,axis=0))==128
    th=np.deg2rad(np.arange(3600)*.1+90.)
    r=np.arange(18.30,18.96,.1)
    P=r[:,None,None]*np.c_[np.cos(th),np.sin(th)][None,:,:]
    a=map_coordinates(g,project(P.reshape(-1,2),m)[:,::-1].T,order=1).reshape(P.shape[:2])
    v=gaussian_filter1d(a.mean(0),4,mode='wrap')
    peaks,props=find_peaks(-np.tile(v,3),distance=175,prominence=22)
    good=(peaks>=len(v))&(peaks<2*len(v))
    top=np.argsort(-props['prominences'][good])[:5]
    angles=np.sort(((peaks[good][top]-len(v))*.1+30.)%360.-30.)
    nominal=np.array(json.loads((H/'模型/spec.json').read_text())['shell']['N_angles_deg'])
    result=dict(registered_positions=len(p),dark_centers_unique=len(np.unique(p,axis=0)),separate_folds_px_50_95_100=np.percentile(errors,[50,95,100]).round(3).tolist(),
       angular_origin='nominal +Y from the array, CCW toward left on the mating face',
       strongest_five_valleys_deg=angles.round(2).tolist(),nominal_deg=nominal.tolist(),difference_deg=(angles-nominal).round(2).tolist(),
       nominal_front_mm_per_px=round(1./math_scale(m),5),socket_contacts_identified=None,
       limits='Dark centers and an apparent slot pattern only. Neither metal type nor number of inserted sockets can be inferred. Parallax between the plate and rim was not corrected.')
    (H/'验证/图像/照片6插座对接面.json').write_text(json.dumps(result,indent=2))
    print(result)
def math_scale(h):
    u=project(np.array([[0,0],[1,0],[0,1]]),h)
    return float(np.mean(np.linalg.norm(u[1:]-u[:1],axis=1)))
if __name__=='__main__':run()
