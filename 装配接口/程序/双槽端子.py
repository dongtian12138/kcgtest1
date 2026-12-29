"""Eliminate the pin and both leaves before running a whole robot.
Unilateral pressure at the rear tube, hood, entry funnel and two curved jaws.
The three input coordinates are depth, eccentricity and its azimuth in one
quadrant. The other quadrants are exact reflections. There is no action ID.
"""
from pathlib import Path
import os,sys,json,hashlib,time,argparse
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
import numpy as np
from multiprocessing import get_context
home=Path(__file__).resolve().parents[1]
base=home.parent/'J599-R2/模型'
sys.path.insert(0,str(base))
import j599.pair as pair
B=pair.B
# More points around the working range and around both clearances.
def grid():
    levels=[(10700,11100,20),(11100,11400,10),(11400,11600,10),(11600,11700,5),
            (11700,12160,4),(12160,12400,10),(12400,13900,25),(13900,14600,20),
            (14600,15020,10)]
    D=np.unique(np.r_[np.concatenate([np.arange(a,b,h)for a,b,h in levels]),15020,11770])/1000.
    radius=np.array([0,1.5,3,5,7,9,11,14,17,20,23,26,29,32,34,36,38,39,40,41,42,43,44,45,46,47,49,51,54,57,60,65,70,80,90,105,120])/1000.
    angle=np.linspace(0.,np.pi/2,13)
    return D,radius,angle
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def signature():
    return dict(script=sha(Path(__file__)),contact=B,implementation=sha(Path(pair.__file__)),tables={
            k:sha(base/'力学'/k)for k in ['FE/leaf_C.csv','FE/pin_C.csv','pin.csv']})
def direct(d,r,a,ndiv=2,dx=None,tilt=(0.,0.)):
    x,y=r*np.array([np.cos(a),np.sin(a)])
    if dx is None:dx=.0015 if 11.57<d<12.27 else .004
    ans=pair.cell(d,offset=(x,y),tilt=tilt,port=True,ndiv=ndiv,tangent_mm=dx)
    if not np.isfinite(ans['port']).all() or ans['blocked']:raise ValueError(('contact',r,a,d))
    return ans
def build(job):
    folder,i=job
    D,R,A=grid()
    dst=folder/('%05d.npy'%i)
    if dst.exists():return i
    d=D[i]
    q=np.zeros((len(R),len(A),3,4))
    for j,r in enumerate(R):
        for l,a in enumerate(A):
            if j==0 and l:q[j,l]=q[0,0];continue
            try:v=direct(d,r,a)
            except Exception as e:raise RuntimeError(('terminal',i,d,r,a))from e
            q[j,l]=v['port']
    tmp=dst.with_suffix('.tmp.npy')
    np.save(tmp,q);tmp.replace(dst)
    return i
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--jobs',type=int,default=2)
    p.add_argument('--cache',type=Path,default=home/'构建/端子')
    a=p.parse_args()
    d,r,t=grid()
    key=signature()
    cache=a.cache/hashlib.sha256(json.dumps(key,sort_keys=True).encode()).hexdigest()[:20]
    cache.mkdir(exist_ok=True,parents=True)
    tic=time.perf_counter()
    print(cache.name,len(d),len(r),len(t),flush=True)
    with get_context('spawn').Pool(a.jobs) as pool:
        for n,i in enumerate(pool.imap_unordered(build,[(cache,j)for j in range(len(d))])):
            if n%8==0:print(n+1,round(d[i],5),round(time.perf_counter()-tic,3),flush=True)
    v=np.stack([np.load(cache/('%05d.npy'%i))for i in range(len(d))])
    assert v.shape==(len(d),len(r),len(t),3,4) and np.max(np.abs(v[0]))==0.
    dest=home/'模型/双槽22D.npz'
    np.savez_compressed(dest,d=d,r=r,a=t,forces=v.astype('<f4'))
    file=home/'验证/双槽表.json'
    key.update(n_D=len(d),n_r=len(r),n_angles=len(t),depth_mm=[d[0],d[-1]],radius_mm=[r[0],r[-1]],sha256=sha(dest),
               points=int(len(d)*len(r)*len(t)),responses=['tube','first_jaw','second_jaw'],
               columns=['x_N','y_N','axial_elastic_N','radial_first_moment_Nmm'],
               radial_stiffness_N_mm=float(v[-1,0,0,1,0]/(.5*B['pin_d']-B['leaf_r'])),
               quantization_max_abs=float(np.max(np.abs(v-v.astype('<f4')))))
    file.write_text(json.dumps(key,indent=2,ensure_ascii=False))
    print('done',dest.name,key['points'],key['radial_stiffness_N_mm'],flush=True)
if __name__=='__main__':main()
