"""Select pre-step screw transforms for testing geometry, never motion input."""
import numpy as np,mujoco as mj,json,sys,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from 整程 import sha
def extract(r,dest):
    out=Path(dest);out.mkdir(exist_ok=True,parents=True)
    m=mj.MjModel.from_binary_path(str(r/'start/live.mjb'));d=mj.MjData(m)
    with np.load(r/'start/carry.npz')as a:mj.mj_setState(m,d,a['live'],mj.mjtState.mjSTATE_INTEGRATION)
    log=r/'finish/m2_steps.f64';pose=r/'finish/trajectory.csv.poses'
    n=min(1350000,log.stat().st_size//144,pose.stat().st_size//248)-16
    l=np.memmap(log,'<f8','r',shape=(n,18));p=np.memmap(pose,'<f8','r',shape=(n,31))
    j=int(np.argmax(l[:,9]>0));a=int(np.argmax(l[:,0]>0));k=int(np.argmin(l[:,17]))
    assert 10<a<n and 10<j<n and n>500000 and l[k,17]<0.
    ids=set(int(x)for x in np.linspace(max(2,min(j,a)-2000),n-97,100))
    for x in [a,j,k,int(np.argmax(l[:,0])),int(np.argmax(l[:,6])),int(np.argmax(l[:,3])),n-40]:
        ids.update(i for i in range(x-4,x+16)if 0<i<n)
    # The closest observed alignments to a 30 degree sector boundary.
    phi=p[:,30];err=np.abs(np.sin(phi*6))
    for x in range(a,n,150000):ids.add(x+int(np.argmin(err[x:min(n,x+150000)])))
    ids=np.array(sorted(ids))
    rows=[]
    for i in ids:
        d.qpos[:]=p[i-1,1:]
        mj.mj_kinematics(m,d);sn=d.body('socket');ring=d.body('ring')
        R=ring.xmat.reshape(3,3).T
        rows.append(np.r_[(R@sn.xmat.reshape(3,3)).T.ravel(),R@(sn.xpos-ring.xpos)])
    mat=np.ascontiguousarray(rows,dtype='<f8')
    assert mat.shape==(len(ids),12)
    w=out/(r.name+'.bin');mat.tofile(w)
    info=dict(case=r.name,n=n,selection=sha(Path(__file__)),steps=ids.tolist(),mjb=sha(r/'start/live.mjb'),frames=sha(w),raw_samples_sha256=hashlib.sha256(p[ids-1].tobytes()).hexdigest(),first_load=j,first_crossing=a,min_gap_step=k,peak_intersection_count=int(l[ids,0].max()),min_gap_mm=float(l[k,17]))
    (out/(r.name+'.json')).write_text(json.dumps(info,indent=1)+'\n')
    print(r.name,len(ids),j,a,k,info['min_gap_mm'],info['peak_intersection_count'],flush=True)
if __name__=='__main__':extract(*map(Path,sys.argv[1:]))
