"""Offline visibility study only. Compare recorded depth with the field
of view of the existing two cameras. Reference transforms in this file
are solely for after-action checks, not supplied to any estimator.
"""
from 进度 import *
from 接触扇区 import get
import mujoco as mj
def check():
    v='P56';p=paths(v,'C_L01')[0];sys.path.insert(0,str(cmodel(v)))
    from twin.dynamics import frame
    from twin.arm import inv,H_B,B_W,G
    from twin.route import CENTER
    from twin import rays
    from scipy.spatial.transform import Rotation
    base=D/v/'抵肩窗口/near/monotone_stop_direct_198/记录'
    cam=base/'camera';e=json.loads((cam/'optics.jsonl').read_text().splitlines()[0])
    t=e['clock'];tr=get(v,base/'trace.csv.poses',31)
    i=np.argmin(np.abs(tr[:,0]-t));assert abs(tr[i,0]-t)<1e-6
    m=mj.MjModel.from_binary_path(str(p/'start/live.mjb'));d=mj.MjData(m)
    with np.load(p/'start/carry.npz')as z:mj.mj_setState(m,d,z['live'],mj.mjtState.mjSTATE_INTEGRATION)
    d.qpos[:]=tr[i,1:]
    mj.mj_kinematics(m,d)
    ring=frame(d,'ring');hand=frame(d,'frozen_hand');socket=frame(d,'socket')
    def degrees(R):return np.rad2deg(np.arctan2(R[1,0],R[0,0]))%45.
    print('reference',np.round((inv(CENTER)@ring)[:3,3],3),'socket obs',np.round((inv(CENTER)@socket)[:3,3],3),'palm',degrees(inv(ring)@hand),'ring',degrees(inv(CENTER)@ring))
    nut=rays.usd('nut');records=[]
    for name,true,nom,r in [('wrist',hand@H_B@B_W,B_W,45.),('fixed',G,inv(CENTER)@G,43.)]:
        tile=rays.Tile(nom,r)
        with np.load(cam/'exposure_198.npz')as f:z,dirs,calib=[f[name+'_'+k]for k in ['z','rays','matrix']]
        optical=inv(ring)@true
        print(name,'view angle',round(np.degrees(np.arccos(abs(optical[2,2]))),2),'reported origin',np.round((inv(CENTER)@calib)[:3,3],3))
        q=nut.depth(tile,optical)
        valid=np.isfinite(z)&np.isfinite(q)
        ids=np.flatnonzero(valid)
        diff=np.abs((z[valid]-q[valid]));use=diff<.6
        xyz=(tile.dirs[valid]@optical[:3,:3].T)*q[valid,None]+optical[:3,3]
        radius=np.linalg.norm(xyz[:,:2],axis=1)
        angle=np.rad2deg(np.arctan2(xyz[:,1],xyz[:,0]))%360.
        side=use&(radius>22.95)
        print('seen',len(ids),use.sum(),side.sum(),'z',np.round(np.quantile(xyz[side,2],[0,.2,.5,.7,1]),3) if np.any(side)else'none')
        for a in [1.,3.,7.5,15.,22.5]:
            Q=np.eye(4);Q[:3,:3]=Rotation.from_euler('z',a,degrees=True).as_matrix()
            y=nut.depth(tile,Q@optical)
            delta=np.minimum(10.,np.abs(y[valid]-q[valid]))
            sample=side&(delta>.45)
            print(a,np.count_nonzero(sample),np.round(np.quantile(delta[side],[.5,.95,.999]),3) if np.any(side)else'none')
            records.append(dict(cam=name,angle=a,eligible=int(use.sum()),edge=int(side.sum()),changed=int(sample.sum())))
    write(D/'持握观测/可见性.json',records)
if __name__=='__main__':check()
