"""Diagnostic positions of exposed digit surfaces in the plug frame.
Uses held trial poses only. The closed-loop controller cannot read them."""
from 进度 import *
import mujoco as mj
def state(m,d,q):
    d.qpos[:]=q;mj.mj_fwdPosition(m,d)
    b=d.body('instrumented_tool');p=b.xpos.copy();U=b.xmat.reshape(3,3)
    def points(i):
        g=m.geom(i);j=g.dataid.item()
        assert g.type.item()==mj.mjtGeom.mjGEOM_MESH and j>=0
        k=m.mesh_vertadr[j]
        v=m.mesh_vert[k:k+m.mesh_vertnum[j]].astype(float)
        x=v@d.geom_xmat[i].reshape(3,3).T+d.geom_xpos[i]
        return (x-p)@U
    def groups(name):
        b=m.body(name)
        return {m.geom(i).name:points(i)for i in range(b.geomadr.item(),b.geomadr.item()+b.geomnum.item())if m.geom_contype[i]!=0}
    return {name:groups(name)for name in ['ring','instrumented_tool','f3Link3','f2Link2','f1Link3']}
def envelope(v,t):
    p,g,o=paths(v,t)
    m=mj.MjModel.from_binary_path(str(p/'start/live.mjb'))
    d=mj.MjData(m);a=raw(p/'finish/trajectory.csv.poses',31)
    seq=lines(p/'finish/trajectory.csv.forces')
    k=sum(int(z['steps']) for z in seq if int(z['index'])<3)
    for turn in [0,.4,.5,.56,.6,.65,.7,.85,1.2]:
        idx=k+int(turn*7680)
        if idx>=len(a):break
        h=state(m,d,a[idx,1:])
        if not turn:
            for name in ['ring','instrumented_tool']:
                A=np.vstack(list(h[name].values()));r=np.linalg.norm(A[:,:2],axis=1)
                print(name, np.round([A[:,2].min(),A[:,2].max(),r.min(),r.max()],3))
                if name=='ring':
                    for z in ['m3_grip','rear_collar','nut_bound']:
                        y=np.vstack([q for tag,q in h[name].items()if tag.startswith(z)])
                        print(z,np.round([y[:,2].min(),y[:,2].max(),np.linalg.norm(y[:,:2],axis=1).max()],3))
        data=[]
        for name in ['f3Link3','f2Link2','f1Link3']:
            B=np.vstack(list(h[name].values()));r=np.linalg.norm(B[:,:2],axis=1)
            f=B[r<24.,2];data.append([r.min(),B[r.argmin(),2],min(f,default=-1)])
        print(turn,np.round(np.ravel(data),2))
if __name__=='__main__':assert __debug__;envelope(*sys.argv[1:3])
