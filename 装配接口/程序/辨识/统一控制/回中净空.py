"""Independent mesh-to-cable separation bound for the added open-hand
roll. Covers discrete physics states from the end of lift through the
exposure. Combines the logged movement bound with the hand motion itself.
The remainder is covered only by contact records. No whole-run approval."""
from pathlib import Path
import sys,math
import numpy as np,mujoco as mj,igl
from 比对实参 import read,sha,write,report
from 指令与驱动 import raw
def radius(u):
    a=np.minimum(u/2,1.)
    return 3.5+(8.2-3.5)*(1-a*a*(3-2*a))
def check(U,v,t):
    src=report/v/'独立起步'/(t+'_回中对照.json');run=read(src);e=U/v/'新策略/联试整程'
    p=e/'整程'/t;model=e/'A/模型';data=model/'data/surfaces.npz'
    assert sha(data)==read(p/'input.json')['source']['data/surfaces.npz']
    profile=read(p/'harness.json');assert (profile['radius_mm'],profile['fan_radius_mm'],profile['nodes'])==(3.5,8.2,33)
    assert sha(p/'start/live.mjb')==read(p/'manifest.json')['start/live.mjb']
    robot=mj.MjModel.from_binary_path(str(p/'start/live.mjb'));d=mj.MjData(robot)
    submargin=1.5*(8.2-3.5)/64
    final={}
    for name,branch in run['records'].items():
        base=U/'独立诊断'/v/t/'开手回中'/name/'记录'
        assert sha(base/'trace.csv.poses')==run['clocks']['trace.csv.poses'][name]
        cable=raw(base/'loom.f64',240);pose=raw(base/'trace.csv.poses',31)
        left=run['matched_steps']-1;right=np.searchsorted(pose[:,0],branch['exposure_s']-1.e-8)
        assert abs(pose[right,0]-branch['exposure_s'])<1.e-7
        start=np.searchsorted(cable[:,0],pose[left,0]+1.e-8,side='right')-1
        end=np.searchsorted(cable[:,0],pose[right,0]+1.e-8,side='right')
        assert start>=0 and end<len(cable)
        times=cable[start:end+1,0]
        begin=np.searchsorted(pose[:,0],times[0]-1.e-8)
        q=pose[begin:right+1];anchor=np.searchsorted(q[:,0],times[:-1]-1.e-8)
        assert np.max(abs(q[anchor,0]-times[:-1]))<1.e-7 and begin<=left
        bucket=np.searchsorted(times,q[:,0]+1.e-8,side='right')-1
        assert np.all(bucket>=0) and bucket.max()==len(anchor)-1
        x=cable[start:end,32:131].reshape(-1,33,3)
        ell=np.r_[np.full(12,12.5),np.full(20,20.)]
        assert np.max(abs(np.linalg.norm(np.diff(x,axis=1),axis=2)-ell))<1.e-5
        bounds=cable[start+1:end+1,8]*1000.+1.e-5
        assert np.max(np.linalg.norm(np.diff(x,axis=0),axis=2)-bounds[:-1,None])<1.e-6
        result={};xyz=np.empty((len(q),robot.nbody,3));rot=np.empty((len(q),robot.nbody,3,3))
        for i,row in enumerate(q):
            d.qpos[:]=row[1:];mj.mj_kinematics(robot,d);xyz[i]=d.xpos;rot[i]=d.xmat.reshape(-1,3,3)
        with np.load(data) as pack:
            for key in sorted(k for k in pack if k.startswith('finger_') and k.endswith('_v')):
                link=key[len('finger_'):-2];idx=robot.body('frozen_hand'if link=='handbase_link'else link).id
                V=pack[key];faces=pack[key[:-1]+'f'].astype('int64')
                R=rot[:,idx];P=xyz[:,idx];r0=R[anchor];p0=P[anchor]
                low=V.min(0);high=V.max(0);center=.5*(low+high);out=np.linalg.norm(V-center,axis=1).max()
                delta=R-r0[bucket];shift=np.linalg.norm(P-p0[bucket]+delta@center,axis=1)+out*np.sqrt(.5*np.sum(delta*delta,axis=(1,2)))
                drift=np.zeros(len(times)-1);np.maximum.at(drift,bucket,shift);drift+=bounds
                a=(x-p0[:,None])@r0
                # AABB-to-segment-box distance is a cheap conservative bound.
                bot=np.minimum(a[:,:-1],a[:,1:]);top=np.maximum(a[:,:-1],a[:,1:])
                gap=np.linalg.norm(np.maximum(0,np.maximum(bot-high,low-top)),axis=2)-radius(np.arange(32))-drift[:,None]-submargin
                tree=None;computed=0
                for n in (4,16,64,256):
                    ia,k=np.nonzero(gap<.20)
                    if not len(ia):break
                    if tree is None:
                        tree=igl.AABB();tree.init(V,faces)
                    for z in range(0,len(ia),256):
                        i=ia[z:z+256];h=k[z:z+256];u=(np.arange(n)+.5)/n
                        at=a[i,h,None,:]+u[None,:,None]*(a[i,h+1,:]-a[i,h,:])[:,None,:]
                        pts=at.reshape(-1,3);D=np.sqrt(tree.squared_distance(V,faces,pts)[0]).reshape(-1,n)
                        coarse=(D-radius(h[:,None]+u[None,:]-.5/n)).min(axis=1)-.5*ell[h]/n-drift[i]-submargin-1.e-7
                        gap[i,h]=np.maximum(gap[i,h],coarse);computed+=len(pts)
                i,h=np.unravel_index(gap.argmin(),gap.shape)
                result[link]=dict(lower_bound_mm=float(gap[i,h]),span=int(h),clock_s=float(times[i]),
                    maximum_hand_shift_mm=float(np.max(shift)),point_tests=computed)
        assert len(result)==13
        tight=min(result,key=lambda link:result[link]['lower_bound_mm'])
        final[name]=dict(cable=sha(base/'loom.f64'),frames=len(times)-1,steps=int(right-left+1),start_s=pose[left,0],end_s=pose[right,0],
            closest_bound_link=tight,lower_mm=result[tight]['lower_bound_mm'],all_positive=all(a['lower_bound_mm']>0. for a in result.values()),per_link=result)
        print(name,right-left+1,tight,final[name]['lower_mm'],final[name]['all_positive'],flush=True)
    write(src.parent/(t+'_回中手线.json'),dict(script=sha(Path(__file__)),evidence=sha(src),case=t,mesh=sha(data),radius_allowance_mm=submargin,
       coverage='All 13 hand meshes to moving cable capsule envelope at sampled integration states during the extra pause or roll and the subsequent settle to exposure. Not a full-scene or continuous-time certificate.',records=final))
if __name__=='__main__':assert __debug__;check(Path(sys.argv[1]).resolve(),sys.argv[2],sys.argv[3])
