"""For each recorded camera tile, check the new rigid geometry against
the viewing cone. No changes to image generation or the optical calibration."""
from pathlib import Path
import os,sys,json,argparse,gzip,base64
import numpy as np,mujoco as mj
from 硬件 import read,sha
from 安装核对 import save,geo

def projected(V,T,slopes):
    # A positive separation of every triangle from at least one side
    # of the viewing frustum rules out even between-pixel coverage.
    Q=(V-T[:3,3])@T[:3,:3]
    x,y,z=[Q[:,:,i] for i in range(3)];l,r,b,t=slopes
    planes=np.stack([x-l*z,r*z-x,y-b*z,t*z-y,z-20.],axis=2)
    margin=planes.max(1).min(1)
    return int(np.count_nonzero(margin>=-1.e-6)),float(-margin.max())
def camera(model,trial,viewer,dest):
    folder=trial/'pickup';prefix=read(folder/'prefix.json');index=read(folder/'index.json')
    for file in ['coordinates.npz','depth.npz']:assert sha(folder/file)==index[file]
    ref=read(trial/'input.json');stem=model/'data/arm_g.xml'
    for file in ['data/arm_g.xml','twin/sensor.py','twin/camera.py','twin/arm.py']:
        assert sha(model/file)==ref['source'][file]
    sys.path[:0]=[str(model),str(model/'finish')]
    from twin.arm import H_B,B_W,G,inv
    from twin.sensor import K,blocks
    assert np.allclose((H_B@B_W)[:3,3],[-150.,0.,60.])
    layers,mount=geo(viewer/'回放数据')
    maxp=max(y[-2]for y in blocks.values());maxf=max(y[-1]for y in blocks.values())
    cam=H_B@B_W;rim=np.stack([(cam@np.array([24.,0.,h,1.]))[:3]for h in (-20.,-10.)])
    # Enclose the complete optical mount in a box. The camera itself was
    # already present in L. Only its connect-to-flange bracket changed.
    from itertools import product
    box=np.array(list(product([float(rim[:,0].min()),-79.5],[-6.,6.],[float(rim[:,2].min()),65.])))
    # Test the actual convex projection of the support, rather than the
    # diagonal of the bounding box, if the loose test is inconclusive.
    from scipy.spatial import ConvexHull
    V=np.concatenate([*layers.values(),box[ConvexHull(box).simplices]])
    m=mj.MjModel.from_xml_path(str(stem));d=mj.MjData(m)
    hand=m.body('frozen_hand').id;flange=m.body('iiwa_link_7').id
    assert m.body_parentid[hand]==flange and m.body_jntnum[hand]==0 and np.allclose(m.body_pos[hand],[0.,0.,45.])
    with np.load(folder/'coordinates.npz')as f:
        poses=np.concatenate([f['stage_'+str(i)][:,:8]for i in range(len(f.files))])
    shots=[]
    with np.load(folder/'depth.npz')as fields:
        for a in prefix['frames']:
            name=a['name'];k=int(round(a['time_s']*prefix['hz']))
            assert abs(poses[k,0]-a['time_s'])<1.e-7,(name,k,poses[k,0],a['time_s'])
            d.qpos[:7]=poses[k,1:8];mj.mj_kinematics(m,d)
            H=np.eye(4);H[:3,3]=d.xpos[hand];H[:3,:3]=d.xmat[hand].reshape(3,3)
            assert np.max(abs(H[:3,3]-d.xpos[flange]-45.*H[:3,2]))<1.e-7
            rays=fields[name+'_rays'];x=rays[:,:,:2].reshape(-1,2)
            assert np.allclose(rays[:,:,2],1.)
            # Invert the recorded principal-point and focal perturbation
            # with the largest bound among the L profiles.
            margin=maxp/K[0,0]+maxf*np.abs(x).max(axis=0)+1.e-6
            lo=x.min(0)-margin;hi=x.max(0)+margin
            params=[lo[0],hi[0],lo[1],hi[1]]
            sensor=cam if name.startswith('socket')else inv(H)@G
            n,dist=projected(V,sensor,params)
            shots.append(dict(name=name,camera=a['camera'],step=k,pixels=len(x),unresolved_triangles=n,
                         separating_margin=dist))
    item=dict(trial=trial.name,setup=sha(model/'model_provenance.json'),record=sha(trial/'input.json'),
          mount=sha(viewer/'回放数据/腕座.js'),code=sha(Path(__file__)),images=index['depth.npz'],poses=index['coordinates.npz'],
          exposures=shots,total_pixels=sum(a['pixels']for a in shots),
          unresolved_exposures=sum(int(s['unresolved_triangles']!=0) for s in shots),
          support='original camera extrinsics and actual exposure times, bounding all original L lens perturbations; simulated geometry only')
    save(dest/'腕座视场'/(trial.name+'.json'),item)
    print(trial.name,len(shots),item['total_pixels'],[(s['name'],s['unresolved_triangles'])for s in shots if s['unresolved_triangles']],flush=True)
if __name__=='__main__':
    if not __debug__:raise SystemExit('verification requires checks')
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('model','trial','viewer','dest'):p.add_argument(k,type=Path)
    a=p.parse_args();camera(*[p.resolve()for p in vars(a).values()])
