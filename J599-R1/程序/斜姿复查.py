"""Rebuild the tilted transforms with scipy instead of the solver C++ math.
Cross-check the registered fixture's contact boundaries with independent FCL.
"""
from 牙面检具 import *
from scipy.spatial.transform import Rotation
import pandas as pd
class Gauge(Pair):
    def hit(self,R,xy,D):
        self.objects[1].setTransform(fcl.Transform(R,np.r_[xy,-D]))
        return bool(fcl.collide(*self.objects,self.request,fcl.CollisionResult()))
    def find(self,R,xy,D):
        hit=lambda x:self.hit(R,xy,x)
        lo=D-.004;hi=D+.004
        if hit(lo) or not hit(hi):raise RuntimeError(('front contact outside bracket',D))
        for i in range(16):
            mid=.5*(lo+hi)
            if hit(mid):hi=mid
            else:lo=mid
        return (lo+hi)/2
def main():
    src=data.parent/'验证/力学'
    poses=json.loads((src/'冻版冲击检具设计.json').read_text())['poses']
    q=pd.read_csv(src/'冻版检具.csv').groupby('pose')['onset_mm'].first()
    ext=[Gauge(list(read_pair(data/'表面'/('threads_%.2f.bin'%step)))) for step in [.5,.25]]
    rows=[]
    for j,p in enumerate(poses):
        R=Rotation.from_euler('XYZ',[p[0]-180,-p[1],-p[2]],degrees=True).as_matrix()
        xy=np.array(p[3:])
        D=q[j]
        a,b=[g.find(R,xy,D) for g in ext]
        # Negative and positive checks away from root bracketing.
        assert not ext[1].hit(R,xy,D-.025) and ext[1].hit(R,xy,D+.025)
        rows.append(dict(pose=j,tilt_x_deg=p[0]-180,tilt_y_deg=-p[1],cw_deg=p[2],x_mm=p[3],y_mm=p[4],
                  detector_mm=D,fcl05_mm=a,fcl025_mm=b,detector_fcl_um=1000*(D-a),refinement_um=1000*(a-b)))
    pd.DataFrame(rows).to_csv(out/'倾斜检具碰牙.csv',index=False)
    d=pd.DataFrame(rows)[['detector_fcl_um','refinement_um']].abs().max();print(d)
    assert d.iloc[0]<.01 and d.iloc[1]<.75
if __name__=='__main__':main()
