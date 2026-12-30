"""Estimate angle increments from unlabeled wrist depth images using only
the eight external sectors of the coupling nut. No plug key classifier,
segmentation from the renderer, simulator poses, force or phase labels.
Optical diagnostics, independent of the registered motion and its grade.
"""
from pathlib import Path
import numpy as np,math,json,time,sys
from scipy.spatial.transform import Rotation
here=Path(__file__).resolve().parent
sys.path[:0]=[str(here.parent),str(here.parent/'并行')]
from 后环测高 import measure,points
from 视觉止口 import readimg
from 整程 import read,sha
def wrap(a,period=45.):
    return (a+.5*period)%period-.5*period
def scan(raw,empty,center,axes,length,fit_rim,rays):
    depth,dirs,reported=raw
    back=measure(empty,raw,center,length,fit_rim)
    if 'rear_center_mm'not in back:return dict(why=back['why'])
    xform=np.linalg.inv(center@axes)@reported
    z0=back['rear_center_mm']-length-.5
    keep=np.isfinite(depth)
    q=dirs[keep]@xform[:3,:3].T*depth[keep,None]+xform[:3,3]
    radius=np.linalg.norm(q[:,:2],axis=1)
    aperture=(radius>21.3)&(radius<24.8)&(q[:,2]>z0+4.5)&(q[:,2]<z0+22.9)
    ids=np.flatnonzero(keep)[aperture]
    if len(ids)<80:return dict(why='narrow radial aperture')
    tile=object.__new__(rays.Tile);tile.dirs=dirs
    angles=np.arange(0.,45.,.5);centerline=np.eye(4);centerline[2,3]=z0
    def render(theta):
        centerline[:3,:3]=Rotation.from_euler('z',-theta,degrees=True).as_matrix()@np.diag([1.,-1.,-1.])
        return rays.usd('nut').depth(tile,np.linalg.inv(centerline)@xform,ids)
    pred=np.array([render(angle)for angle in angles]);y=depth[keep][aperture]
    # Reject uninformative or grossly occluded rays with respect to the
    # entire set of modeled rotations. Use the same rays at every angle.
    width=np.ptp(np.minimum(10000.,pred),axis=0)
    used=(width>.6)&(np.min(np.abs(pred-y),axis=0)<1.)
    if np.sum(used)<80:return dict(why='unresolved sleeve')
    dist=np.minimum(1.2,abs(pred[:,used]-y[used]))**2
    residual=np.sum(dist,axis=1)
    phi=float(angles[np.argmin(residual)])
    # A leave-one-sector-out spread, not a statistical confidence bound.
    xy=q[aperture][used,:2]
    labels=np.floor((np.arctan2(xy[:,1],xy[:,0])+np.pi)*6/np.pi).astype(int)
    samples=[]
    for group in np.unique(labels):
        if (labels!=group).sum()<40:continue
        val=np.sum(dist[:,labels!=group],axis=1)
        samples.append(abs(float(wrap(angles[val.argmin()]-phi))))
    if len(samples)<3:return dict(why='inadequate support')
    roll=float(np.rad2deg(np.arctan2(xform[1,0],xform[0,0])))
    return dict(why='measured',angle=phi,roll=roll,rays=int(used.sum()),sector_delta=max(samples),support=len(samples),
        trimmed_error=float(residual.min()/used.sum()))
def solve(model,trial,scene,out):
    sys.path.insert(0,str(model))
    from twin.estimate import fit_rim
    from twin.route import CENTER
    from twin import rays
    empty_path=trial/'pickup/depth.npz';p=read(trial/'input.json')
    assert sha(empty_path)==read(trial/'manifest.json')['pickup/depth.npz']
    for f in ['twin/rays.py','data/surfaces.npz']:assert sha(model/f)==p['source'][f]
    length=31. if read(model/'model_provenance.json')['target']=='TE'else 30.31
    with np.load(empty_path)as u:empty=[u['fixture_'+k].copy()for k in ('z','rays','matrix')]
    origin,basis,_,_=fit_rim(points(empty,CENTER),True)
    axes=np.eye(4);axes[:3,:3]=basis;axes[:3,3]=origin
    rays.usd('nut')
    out.mkdir(parents=True,exist_ok=True)
    entries=[]
    # Do not load the visibility report or the original robot log.
    for f in sorted(scene.glob('observation_*_wrist.npz')):
        t=time.perf_counter()
        est=scan(readimg(f),empty,CENTER,axes,length,fit_rim,rays)
        ms=1000*(time.perf_counter()-t)
        with np.load(f)as u:ts=float(u['utc_sim'])
        entries.append(dict(time_s=ts,sample=f.name,sha=sha(f),estimate=est,cost_ms=ms))
    keep=[o for o in entries if o['estimate']['why']=='measured']
    info=dict(case=trial.name,branch=scene.name,code=sha(Path(__file__)),blank=sha(empty_path),
         frames=len(entries),kept=len(keep),input_records=entries,active=False)
    if len(keep)>1 and len(keep)==len(entries) and np.max(np.diff([r['time_s']for r in keep]))<.32:
        angles=np.array([q['estimate']['angle']for q in keep]);d=wrap(np.diff(angles))
        wrist=np.array([q['estimate']['roll']for q in keep]);w=-wrap(np.diff(wrist),360.)
        info.update(sleeve_deg=float(d.sum()),wrist_deg=float(w.sum()),relative_deg=float((d-w).sum()),
            max_step_deg=float(max(abs(d))),largest_sector_delta=float(max(q['estimate']['sector_delta']for q in keep)))
    dst=out/(trial.name+'_'+scene.name+'.json')
    dst.write_text(json.dumps(info,ensure_ascii=False,indent=1,allow_nan=False)+'\n')
    print(trial.name,scene.name,len(keep),len(entries),info.get('sleeve_deg'),info.get('wrist_deg'),np.median([r['cost_ms']for r in entries]),flush=True)
if __name__=='__main__':
    assert __debug__;solve(*[Path(f).resolve()for f in sys.argv[1:5]])
