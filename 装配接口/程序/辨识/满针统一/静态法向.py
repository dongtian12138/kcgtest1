"""Geometry-only directional screen. No arm command, stepping or scoring.
Sample alternative *relative* orientations and axial locations at a held
finger posture. Translate workpiece radially per finger only to find first
contact. These three virtual placements are not a physical grasp. Never
use any pose, relative angle or score from this screen online."""
from 进度 import *
import mujoco as mj,time

def test(v,t,j,step=0.25):
    u,g,o=paths(v,t);f=u/'finish'
    seq=lines(f/'trajectory.csv.forces')
    z=next(x for x in seq if int(x['index'])==j and x['act']=='6')
    tick=sum(int(x['steps'])for x in seq if 0<=int(x['index'])<j)-1
    q=raw(f/'trajectory.csv.poses',31)[tick,1:].copy()
    model=mj.MjModel.from_binary_path(str(u/'start/live.mjb'));data=mj.MjData(model)
    with np.load(u/'start/carry.npz')as a:mj.mj_setState(model,data,a['live'],mj.mjtState.mjSTATE_INTEGRATION)
    ring=model.body('ring').id;body=model.body('instrumented_tool').id
    ix=model.jnt_qposadr[model.body(body).jntadr[0]]
    assert ix==21 and ring==26 and body==25
    data.qpos[:]=q;mj.mj_fwdPosition(model,data)
    # This private geometry-only copy never integrates dynamics. Exclude
    # unrelated pairs but require identical finger-ring contacts at the
    # originating pose. No scene file is changed.
    def signature():
        return [(int(c.geom[0]),int(c.geom[1]),float(c.dist))for c in data.contact
             if ring in model.geom_bodyid[c.geom] and any(k in (13,17,22)for k in model.geom_bodyid[c.geom])]
    ref=signature()
    inactive=~np.isin(model.geom_bodyid,[13,17,22,ring])
    model.geom_contype[inactive]=0;model.geom_conaffinity[inactive]=0
    model.body_contype[~np.isin(np.arange(model.nbody),[13,17,22,ring])]=0
    model.body_conaffinity[~np.isin(np.arange(model.nbody),[13,17,22,ring])]=0
    mj.mj_fwdPosition(model,data)
    assert signature()==ref
    direction=np.zeros((3,3));counts=np.zeros(3)
    def active(k):
        for c in data.contact:
            a,b=c.geom
            if model.geom_bodyid[a]==ring:a,b,sign=b,a,-1.
            elif model.geom_bodyid[b]==ring:sign=1.
            else:continue
            who={22:0,17:1,13:2}.get(model.geom_bodyid[a])
            if who is None or k is not None and k!=who:continue
            yield c,who,sign
    axis=data.xmat[ring].reshape(3,3)[:,2].copy()
    for c,k,n in active(None):direction[k]+=c.pos-data.xpos[ring];counts[k]+=1
    assert min(counts)>0
    direction-=((direction@axis)[:,None])*axis
    direction/=np.linalg.norm(direction,axis=1,keepdims=True)
    # Ring z axis points toward the seat. Retreat the ring relative to
    # the pads to sample a deeper hand approach.
    def snap(dz,angle,k,slide):
        data.qpos[:]=q
        data.qpos[21:24]+=direction[k]*slide-axis*dz
        data.qpos[29]+=math.radians(angle)
        mj.mj_fwdPosition(model,data)
        rows=[]
        for c,a,sign in active(k):
            off=c.pos-data.xpos[ring]
            tangent=np.cross(axis,off)
            radius=np.linalg.norm(tangent)
            co=float(sign*c.frame[:3]@tangent/radius)
            norm=float(sign*c.frame[:3]@axis)
            rows.append((float(c.dist),co,norm,float(radius),float(-axis@off-half(v))))
        return rows
    angles=np.arange(0.,45.,step)
    arr=[]
    for dz in (-.5,0.,.4,.8,1.2):
        for angle in angles:
            for k in range(3):
                lo=-.7;hi=.7;found=False
                for h in range(10):
                    slide=.5*(lo+hi)
                    if snap(dz,angle,k,slide):hi=slide;found=True
                    else:lo=slide
                if not found:continue
                points=snap(dz,angle,k,hi+.002)
                if not points:continue
                # Report the cone direction only. No clamping forces or
                # stiffness are assigned to these isolated placements.
                p=min(points);c=p[1]
                top=1. if c>=math.cos(math.atan(.45)) else (c+.45*math.sqrt(max(0.,1.-c*c)))/math.sqrt(1.+.45**2)
                arr.append([dz,angle,k+1,hi,p[1],p[2],p[3],p[4],top,len(points)])
    a=np.array(arr)
    fields='dz_mm,extra_angle_deg,digit,radial_offset_mm,normal_dot_drive,normal_dot_z,radius_mm,centre_mm,ideal_tangential_fraction,contact_points'
    out=o/('几何投影-'+str(j)+'.csv')
    np.savetxt(out,a,header=fields,comments='',delimiter=',',fmt='%.9g')
    profile=[]
    for dz in sorted(set(a[:,0])):
        r=a[a[:,0]==dz]
        n=np.array([np.max(r[(r[:,1]==w),4],initial=-1)for w in angles])
        tr=np.array([r[(r[:,1]==w),4]for w in angles if np.sum(r[:,1]==w)==3])
        pos=(tr>0.25).sum(1)
        result=dict(dz=float(dz),valid=len(tr),slope_coverage=np.bincount(pos,minlength=4).tolist(),median_co=float(np.median(n)),maximum_co=float(np.max(n)),
              nominal_s=np.percentile(r[:,7],[5,50,95]).tolist(),single_point_fraction=float(np.mean(r[:,-1]==1)))
        print(result,flush=True)
        profile.append(result)
    write(o/('几何投影-'+str(j)+'.json'),dict(reader=sha(Path(__file__)),sample=hashlib.sha256(q.tobytes()).hexdigest(),tick=tick,
          integration_steps=0,table=sha(out),trial=t,motion=j,actual_input=sha(u/'input.json'),posture_only=True,
          summary=profile,warning='Separate radial touches, no pressure assigned. Neither simultaneously achievable screening forces nor commanded angles.'))
if __name__=='__main__':assert __debug__;test(*sys.argv[1:3],int(sys.argv[3]),float(sys.argv[4])if len(sys.argv)>4 else .25)
