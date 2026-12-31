"""Static FCL checks for axial relief *before* correcting pose. Compare
only the same recorded mesh and captured orientational error. Neither the
insertion pose nor a simulated reaction is used as a controller signal."""
from pathlib import Path
import sys,math,numpy as np
from scipy.spatial.transform import Rotation,Slerp
from 比对实参 import report,read,write,sha,root
sys.path.insert(0,str(root/'程序/壳体柔度'))
from witness import objects,shifted_pair
def survey(U,v,tag):
    folder=report/v/'独立起步';ref=folder/(tag+'_起牙干涉.json');doc=read(ref)
    mesh=U/v/'新策略/联试整程/A/模型/finish/socket.bin';assert sha(mesh)==doc['surface']
    parts=objects(mesh);points=[]
    for x in doc['points']:
        p=x['probes']
        t=np.array(p['recorded']['pose']);w=np.array(p['both']['pose'])
        def rot(y):return y[:9].reshape(3,3)
        def pos(y):return -rot(y)@y[9:]
        assert np.linalg.norm(pos(w)[:2])<1.e-9
        arm=np.diag([-1.,1.,-1.])@Rotation.from_euler('z',x['spin_rad']).as_matrix()
        r0,r1=[rot(y)@arm.T for y in [t,w]]
        turn=Slerp([0.,1.],Rotation.from_matrix(np.stack([r0,r1])))
        fractions=np.linspace(0.,1.,9);poses=turn(fractions).as_matrix()
        grid=[]
        # Relative rigid poses, no prescribed movement of the motor or wires.
        for lift in np.arange(0,1001,50):
            n=[]
            for a,r in zip(fractions,poses):
                R=r@arm;z=np.array(x['position']);z[:2]*=(1.-a);z[2]+=lift/1000.
                ring=z-r[:,2]*x['play_mm'];tr=np.r_[R.ravel(),-R.T@ring]
                if lift==0 and a in (0.,1.):
                    assert np.max(abs(tr-(w if a==1. else t)))<1.e-9
                pairs=shifted_pair(parts,tr,0.);n.append(len(pairs))
            grid.append(dict(relief_um=int(lift),pairs=n))
        assert grid[0]['pairs'][0]==len(p['recorded']['fcl_pairs'])and grid[0]['pairs'][-1]==len(p['both']['fcl_pairs'])
        free=[y['relief_um']for y in grid if not any(y['pairs'])]
        points.append(dict(frame=x['frame'],first_sample_clear_all=free[0]if free else None,grid=grid))
        print(x['frame'],free,grid[0]['pairs'],flush=True)
    write(folder/(tag+'_几何释放.json'),dict(geometry=sha(mesh),evidence=sha(ref),code=sha(Path(__file__)),fractions=fractions.tolist(),
         pose_count=sum(len(q['grid'])*len(fractions) for q in points),pairs_per_pose=9,frames=points,
         sweep='0 to 1 mm axial offset, 50 microns per sample. Re-express tilt and center jointly. No claim about continuous motion, reachability, safety or real clearances.'))
if __name__=='__main__':assert __debug__;survey(Path(sys.argv[1]),*sys.argv[2:4])
