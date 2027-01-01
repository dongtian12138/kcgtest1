"""Only the common swivel of the two outside fingers is changed.
Kinematic check and command use independent data. No state from the
geometry check appears in a controller command."""
from 指令 import once

def unload_strong(s):
    a='''                if(flat && support && touch.useful && !touch.lost &&
                   !reg.active && !bridge.bad && tripod::min3(bridge.smooth)>bridge.band()){
                    const auto& e=reg.model;
                    const double lateral1=e.side[2]-tripod::mu*e.normal[2];
                    const double lateral3=e.side[0]-tripod::mu*e.normal[0];
                    const double baseline=service()/(.003*tripod::radius);
                    constexpr double range=2.*(.45*3.141592653589793/180.);
                    const double aim=range*tripod::bound((lateral1-lateral3)/baseline,1.);'''
    b='''                if(flat && support && !reg.active && !bridge.bad &&
                   tripod::min3(bridge.smooth)>bridge.band()){
                    // Positive swivel moves F1 forward and F3 backward.
                    // Reduce tangential travel of the more engaged outer
                    // pad, keeping the original speed and release limits.
                    const auto& e=reg.model;
                    const double band=3.*reference.sm/(.001*tripod::radius);
                    const double lateral1=std::max(0.,e.side[2]-tripod::mu*e.normal[2]-band);
                    const double lateral3=std::max(0.,e.side[0]-tripod::mu*e.normal[0]-band);
                    const double baseline=service()/(.003*tripod::radius);
                    constexpr double range=2.*(.45*3.141592653589793/180.);
                    const double aim=range*tripod::bound((lateral3-lateral1)/baseline,1.);'''
    return once(s,a,b)

def verify():
    from 进度 import D,O,paths,write,sha
    from pathlib import Path
    import numpy as np,mujoco as mj
    d=D/'P55/瞬态/C_L05_193/exact_0_59808/记录'
    p,_,_=paths('P55','C_L05')
    f=d/'trace.csv.poses';q=np.memmap(f,dtype='<f8',mode='r').reshape(-1,31)
    m=mj.MjModel.from_binary_path(str(p/'start/live.mjb'));x=mj.MjData(m)
    with np.load(p/'start/carry.npz')as z:mj.mj_setState(m,x,z['live'],mj.mjtState.mjSTATE_INTEGRATION)
    rows=[[],[],[]]
    for j in np.linspace(0,len(q)-1,50).astype(int):
        x.qpos[:]=q[j,1:];mj.mj_fwdPosition(m,x)
        axis=x.body('ring').xmat.reshape(3,3)[:,2]
        for c in x.contact:
            body=m.geom_bodyid[c.geom]
            if 26 not in body:continue
            i=int(body.sum()-26)
            if i not in [22,17,13]:continue
            n=c.pos-x.body('ring').xpos
            n-=axis*(axis@n);n/=np.linalg.norm(n)
            t=np.cross(axis,n);J=np.zeros((3,m.nv))
            mj.mj_jac(m,x,J,None,c.pos,i)
            # Axes 7 and 16 share one input on this hand.
            u=J[:,7]+J[:,16]
            rows[[22,17,13].index(i)].append([t@u,n@u,axis@u])
    results=[]
    for j,r in enumerate(rows):
        a=np.asarray(r);assert len(a)>0
        if j==1:assert np.all(np.abs(a)<1.e-8)
        elif j==0:assert (a[:,0]>0.).all()
        else:assert (a[:,0]<0.).all()
        results.append(dict(finger=j+1,points=len(a),unit='mm/rad',min=a.min(0).tolist(),max=a.max(0).tolist(),median=np.median(a,axis=0).tolist()))
    write(O/'P55/掌轴运动核对.json',dict(offline=True,simulation_steps=0,samples=50,source=sha(f),mechanics=sha(p/'start/live.mjb'),
         reader=sha(Path(__file__)),order=['circumferential','outward','axial'],responses=results))
    for a in results:print(a['finger'],a['points'],np.round(a['median'],4))
if __name__=='__main__':assert __debug__;verify()

def during_scan(s):
    """Re-use the one existing palm axis in the search. Stationarity of
    the contact proof is never inferred from a commanded palm angle."""
    # One half flute in the local tangential coordinate. Use an upper
    # sensitivity from the two sampled pads as a local design value.
    k='''                if(flat && support && touch.useful && !touch.lost &&
                   !reg.active && !bridge.bad && tripod::min3(bridge.smooth)>bridge.band()){'''
    s=once(s,k,k.replace('touch.useful && !touch.lost','touch.useful'))
    k='''                    const double aim=range*tripod::bound((lateral1-lateral3)/baseline,1.);'''
    return once(s,k,'''                    constexpr double one_side=tripod::radius*(.92*3.141592653589793/180.)/6.7;
                    const double goal=touch.lost?one_side*tripod::bound((lateral3-lateral1)/baseline,1.):
                                                range*tripod::bound((lateral1-lateral3)/baseline,1.);
                    const double aim=goal;''')
