"""Conditional swept clearance, independent of the dynamics.
Cover all poses whose first 21 scalar joint coordinates lie between a
pair of adjacent saved samples. The socket is fixed in the base frame.
For each downstream convex piece turn the hinges in order from base to
tip. At each hinge, rotations already applied to the upstream links carry
that hinge and the piece rigidly, so their initial relative distance still
bounds the arc. Sum reach times absolute joint change. This enclosure may
be conservative. It cannot rule out excursions outside the endpoint box.
"""
from 法兰间距 import *
def bounded(m,d,states,separation):
    n=len(states)
    assert n>=2 and separation.shape==(n,3) and m.body('socket').weldid[0]==0
    bodies=[(int(b),np.max(np.linalg.norm(verts,axis=1)))for finger in points(m)for b,verts in finger]
    assert len(bodies)==9 and len({k for k,v in bodies})==9
    radius=[];heads=[]
    for b,maxrad in bodies:
        path=[]
        while b!=0:
            assert int(m.body_mocapid[b])<0
            path.extend(int(k)for k in np.flatnonzero(m.jnt_bodyid==b))
            b=int(m.body_parentid[b])
        assert path and max(path)<21
        assert all(m.jnt_type[j]==mj.mjtJoint.mjJNT_HINGE for j in path)
        heads.append(path);radius.append(maxrad)
    poses=np.empty((n-1,9,3));joint=np.empty((n-1,21,3))
    ids=[b for b,_ in bodies]
    for k,q in enumerate(states[:-1]):
        d.qpos[:]=q;mj.mj_kinematics(m,d)
        joint[k]=d.xanchor[:21]
        poses[k]=d.xpos[ids]
    delta=abs(np.diff(states[:,m.jnt_qposadr[:21]],axis=0))
    bound=np.zeros((n-1,3))
    for i,path in enumerate(heads):
        spans=np.linalg.norm(poses[:,i:i+1]-joint[:,path],axis=2)+radius[i]+1.e-5
        shift=(spans*delta[:,path]).sum(axis=1)
        bound[:,i//3]=np.maximum(bound[:,i//3],shift)
    # Clip at 1 mm on the safe side as in 法兰间距. Positive-distance
    # support intervals have width at most 2e-7 mm. Use extra slack for
    # transforms and conservative AABB culling; never certify penetration.
    margin=np.maximum(0.,separation[:-1]-1.e-6)-bound
    return dict(boxes=n-1,step_displacement_max_mm=bound.max(0).tolist(),
        min_lower_bound_mm=margin.min(0).tolist(),unresolved_steps=(margin<=0.).sum(0).tolist(),
        within_sample_box_clear=bool((margin>0.).all()and np.all(separation[-1]>1.e-6)))
def pilot(v,t,s,j):
    folder=D/v/s/'记录';p=paths(v,t)[0]
    finite=O/v/'松力轨迹'/('-'.join(s.split('/'))+'_'+str(j)+'_有限面.json')
    if not finite.is_file():gauge(v,t,s,j)
    model=mj.MjModel.from_binary_path(str(p/'start/live.mjb'));data=mj.MjData(model);load(model,data,p)
    rec=read(finite);doc=O/v/(s+'.json')
    assert rec['input']==sha(folder.parent/'登记.json') and rec['pilot']==sha(doc)
    a=get(v,folder/'trace.csv.guard',78);u=get(v,folder/'trace.csv.poses',31)
    h=rec['tick']-int(a[0,0])+round(a[0,3]*7680)-1
    lo,hi=rec['relative_steps']
    q=u[h+lo-1:h+hi-1,1:]
    R,_,_=distance(model,data,q)
    assert np.array_equal(R[:,:,0].min(0),rec['signed_mm'])
    res=bounded(model,data,q,R[:,:,0])
    write(finite.with_name(finite.name.replace('_有限面','_步间')),dict(pilot=s,action=j,finite=sha(finite),
          observer=sha(Path(__file__)),bounds=res,scored=False))
    print(v,t,s.split('/')[-2],j,np.round(res['min_lower_bound_mm'],6),res['unresolved_steps'])
    return res
if __name__=='__main__':assert __debug__;pilot(*sys.argv[1:4],int(sys.argv[4]))
