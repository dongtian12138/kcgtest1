"""Compare paired surfaces at the pose before every logged integration step.
Reconstruct mocap from the saved state, not from a fixed socket location.
"""
import sys,os
from pathlib import Path
import hashlib, json, time
import mujoco as mj
import numpy as np, pandas as pd, fcl
from functools import lru_cache
def model(fp):
    nv,nf=np.fromfile(fp,'<i4',count=2)
    v=np.fromfile(fp,'<f8',count=nv*3).reshape(nv,3)
    f=np.fromfile(fp,'<i4',count=nf*3).reshape(nf,3)
    b=fcl.BVHModel()
    b.beginModel(nf,nv)
    b.addSubModel(v,f)
    b.endModel()
    return fcl.CollisionObject(b),v,f
source=Path(__file__).resolve().parent
mesh=source.parents[1]/'盲扫装配/finish/socket.bin'
key=hashlib.sha256(mesh.read_bytes()).hexdigest()
with mesh.open('rb') as fp:
    seat,va,ta=model(fp);ring,vb,tb=model(fp)
    assert not fp.read(1)
request=fcl.CollisionRequest(num_max_contacts=1)
class Read:
    def __init__(self,p):
        self.path=Path(p)
        g=self.path/'finish';self.g=g
        req=json.loads((g/'request.json').read_text())
        assert req['model']==key
        self.rate=req['sub']*1920
        m=self.m=mj.MjModel.from_binary_path(str(self.path/'start/live.mjb'))
        d=self.d=mj.MjData(m)
        with np.load(self.path/'start/carry.npz',allow_pickle=False)as state:
            mj.mj_setState(m,d,state['live'],mj.mjtState.mjSTATE_INTEGRATION)
        self.first=d.qpos.copy()
        self.seat=d.body('socket')
        self.ring=d.body('ring')
        self.t0=d.time
        self.X=np.memmap(g/'trajectory.csv.poses',mode='r',dtype='<f8').reshape(-1,25)
        self.log=pd.read_csv(g/'trajectory.csv',usecols=['index','act','t','thread_gap','thread_normal','item_z','nut_z'])
        k=np.rint((self.log.t.to_numpy()-self.t0)*self.rate).astype(np.int64)-1
        assert k.min()>=0 and k.max()<len(self.X)
        assert np.abs(self.X[k,0]-self.log.t.to_numpy()).max()<1.e-6
        self.log['tick']=k
    def pose(self,k):
        d=self.d;d.qpos[:]=self.X[k-1,1:] if k else self.first
        mj.mj_kinematics(self.m,d)
        R=self.ring.xmat.reshape(3,3).T
        return R@self.seat.xmat.reshape(3,3),R@(self.seat.xpos-self.ring.xpos)
    def hit(self,k):
        R,t=self.pose(k)
        seat.setTransform(fcl.Transform(R,t))
        return int(fcl.collide(seat,ring,request,fcl.CollisionResult())>0)
    def check(self,n):
        t=time.monotonic()
        q=self.log if n<=0 else self.log.iloc[np.unique(np.linspace(0,len(self.log)-1,n,dtype=int))].copy()
        q['hit']=[self.hit(k)for k in q.tick]
        bad=q[(q.hit>0)&(q.thread_gap>1e-7)]
        print(self.path.name,len(q),'hit',q.hit.sum(),'positive+',len(bad),'empty+',int((bad.thread_gap>1e8).sum()),'t',round(time.monotonic()-t,1),flush=True)
        if len(bad):print(bad.iloc[[0,-1]].to_string(index=False),flush=True)
        return q
if __name__=='__main__':
    for arg in sys.argv[2:]:
        Read(arg).check(int(sys.argv[1]))
