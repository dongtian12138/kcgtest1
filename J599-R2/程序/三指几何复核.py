"""Read-only geometric audit with historical physical hand meshes and sampled coordinates.
This is not a rollout. No change to archived plant, action sequence, or controller.
"""
from pathlib import Path
import csv,math,os,sys,json,time,hashlib
import numpy as np,mujoco as mj,fcl
from scipy.spatial import ConvexHull
from j599 import config,data
from 基线检具 import compile_lib
import ctypes as ct
from j599.grip import bvh,read_surface
out=data.parent/'验证/手指';out.mkdir(exist_ok=True)
TIPS=(12,14,17)
flip=np.diag([-1.,1.,-1.])
def obj(v,f):
    m=fcl.BVHModel()
    m.beginModel(len(f),len(v));m.addSubModel(np.ascontiguousarray(v,dtype='<f8'),np.ascontiguousarray(f,dtype='<i4'));m.endModel()
    return fcl.CollisionObject(m)
def bound(m):
    g=m.geom('nut_bound');m0=m.mesh(g.dataid[0]);i=m0.vertadr[0]
    R=np.zeros(9);mj.mju_quat2Mat(R,g.quat)
    pts=m.mesh_vert[i:i+m0.vertnum[0]].astype(float)@R.reshape(3,3).T+g.pos
    hull=ConvexHull(pts)
    return obj(pts,hull.simplices)
def set_pose(shape,A,t):
    shape.setTransform(fcl.Transform(np.ascontiguousarray(A),np.ascontiguousarray(t)))
def touch(a,b):
    return fcl.collide(a,b,fcl.CollisionRequest(num_max_contacts=1,enable_contact=False),fcl.CollisionResult())>0
def gap(a,b):
    r=fcl.DistanceResult()
    d=fcl.distance(a,b,fcl.DistanceRequest(enable_nearest_points=True),r)
    return d
def actual(hand,ring,R,t,n,window=2.0):
    def check(s):set_pose(hand,R,t+s*n);return touch(hand,ring)
    # A radial search gives the shift to first surface crossing near the grip.
    # Report no bracket rather than replacing an unresolved case with the window size.
    k=check(0)
    a,b=(0.,window)if k else (-window,0.)
    if check(b) or not check(a):return None
    for _ in range(14):
        c=.5*(a+b)
        if check(c):a=c
        else:b=c
    return -.5*(a+b)
def read_scene(base):
    ma=base/'assembly/data'
    a=np.load(ma/'surfaces.npz',allow_pickle=False)
    m=mj.MjModel.from_xml_path(str(ma/'grasp.xml'))
    assert (m.nq,m.body(19).name,m.body(20).name)==(24,'instrumented_tool','ring')
    hand={};names=[];supports={}
    # Convex support is exact for distance along the plane normal, including concave fingers.
    names=json.loads((ma/'source.json').read_text())['link_order'][8:]
    for j,k in enumerate(names,9):
        assert m.body(j).name==('frozen_hand' if j==9 else k)
        v=a['finger_'+k+'_v'];faces=a['finger_'+k+'_f']
        ch=ConvexHull(v)
        ids,tris=np.unique(ch.simplices,return_inverse=True)
        supports[j]=(v[ids],tris.reshape(-1,3))
        if j in TIPS:
            hand[j]=obj(v,faces),.5*(v.min(0)+v.max(0))
    return m,hand,supports,bound(m)
def table(f,rows):
    with (out/f).open('w',encoding='utf-8-sig',newline='')as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def fullcheck(supports):
    lib=compile_lib('minplane',Path(__file__).with_name('法兰全步.cpp'))
    f=ct.CDLL(str(lib)).clearance;P=ct.c_void_p
    f.argtypes=[P,P,P,ct.c_int,P,P,P,P,ct.c_double,P];f.restype=ct.c_int
    pts=np.ascontiguousarray(np.concatenate([m[0]for m in supports.values()]),dtype='<f8')
    faces=np.ascontiguousarray(np.concatenate([m[1]for m in supports.values()]),dtype='<i4')
    nums=np.array([[len(p),len(t)]for p,t in supports.values()],dtype='<i4')
    def solve(m,d,q,tr,height):
        result=np.zeros((9,2))
        assert q.shape[1]==25 and q.dtype==np.float64 and q.flags.c_contiguous
        e=f(m._address,d._address,q.ctypes.data,len(q),tr.ctypes.data,pts.ctypes.data,faces.ctypes.data,nums.ctypes.data,height,result.ctypes.data)
        if e:raise RuntimeError(e)
        return result
    return solve
def main(base):
    m,hand,supports,reference=read_scene(base);d=mj.MjData(m);ring=bvh('nut');plate=bvh('flange');fixed=bvh('fixed');core=bvh('core');socket=bvh('socket')
    check=fullcheck(supports)
    records=[];limits=[];reports=[];flange_z=config['shell']['flange_end']-config['shell']['flange_thickness']
    for case in sorted((base/'运行').iterdir()):
        if not (case/'pickup/parameters.json').is_file():continue
        t0=time.time()
        frame=np.array(json.loads((case/'pickup/parameters.json').read_text())['socket']);centre=frame[:3,3];e=frame[:3,2]
        start=np.load(case/'start/poses.npy',mmap_mode='r',allow_pickle=False)
        finish=np.memmap(case/'finish/trajectory.csv.poses',dtype='<f8',mode='r').reshape(-1,25)
        seam=np.load(case/'start/carry.npz',allow_pickle=False)['live'][:25][None].copy()
        blocks=(start,seam,finish)
        samples=sum(len(a)for a in blocks)
        assert np.max(abs(seam[0,1:4]-start[-1,1:4]))<.05
        tests=[]
        prev=np.load(case/'pickup/coordinates.npz',allow_pickle=False)
        for j,stage in enumerate(csv.DictReader((case/'pickup/history.csv').open())):
            if stage['stage'] in ('proof','ready'):
                v=prev[f'stage_{j}'][-1,np.r_[0:23,36:38]]
                tests.append((stage['stage'],v,None))
        steps=int(json.loads((case/'start/start.json').read_text())['log']['ticks'])
        tests.extend([('seek',start[steps-1],None),('settle',seam[0],None)])
        results=[check(m,d,q,frame,flange_z) for q in blocks]
        min_tip=1.e5
        for j in supports:
            k=int(np.argmin([r[j-9,0]for r in results]));g,idx=results[k][j-9]
            pose=blocks[k][int(idx)];d.qpos[:]=pose[1:];mj.mj_kinematics(m,d)
            mesh_gap=None
            if j in TIPS:
                a=frame[:3,:3].T
                handmesh,_=hand[j];set_pose(handmesh,a@d.xmat[j].reshape(3,3),a@(d.xpos[j]-centre))
                mesh_gap=gap(handmesh,plate)
                min_tip=min(min_tip,g)
                assert mesh_gap+1e-4>=g or mesh_gap<0.
            limits.append(dict(case=case.name,link=m.body(j).name,points=samples,approach='CAD_support',
                   min_projected_plane_gap_mm=g,plate_distance_at_min_mm=mesh_gap,t_s=pose[0],depth_mm=(centre-pose[16:19])@e))
        D=(centre-finish[:,16:19])@e
        for d0 in (7.85,9.0,12.0,14.0):
            if d0<=D.max():
                idx=int(np.argmin(abs(D-d0)))
                tests.append(('depth_'+str(d0),finish[idx],D[idx]))
        tests.append(('max_depth',finish[np.argmax(D)],np.max(D)))
        for name,v,D_i in tests:
            if D_i is None and name!='proof':D_i=(centre-v[16:19])@e
            q=v[None,:];i=0
            d.qpos[:]=q[i,1:];mj.mj_kinematics(m,d)
            # Legacy pose is referred to play = 0 at mid-travel. Preserve distance from the
            # forward thrust shoulder, allowing the observed elastic overstep.
            A=d.xmat[20].reshape(3,3).T
            O=d.xpos[20].copy()
            B=flip@A
            shift=.5-d.qpos[-2]
            origin=d.xpos[19]+d.xmat[19].reshape(3,3)[:,2]*shift
            for j in TIPS:
                h,c=hand[j];R=d.xmat[j].reshape(3,3)
                results=[]
                statuses=[]
                for angle,offset,hardware in ((A,O,reference),(B,origin,ring),(B,O,ring)):
                    t=angle@(d.xpos[j]-offset);a=angle@R
                    g=a@c+t;g[2]=0.
                    set_pose(h,a,t)
                    status=touch(h,hardware);statuses.append(status)
                    results.append(actual(h,hardware,a,t,g/np.linalg.norm(g)))
                a,b,exact=results
                qa=d.xmat[19].reshape(3,3).T
                set_pose(h,qa@R,qa@(d.xpos[j]-d.xpos[19]))
                touch_core=touch(h,core);touch_lock=touch(h,fixed)
                A0=frame[:3,:3].T
                set_pose(h,A0@R,A0@(d.xpos[j]-centre))
                touch_s20=touch(h,socket)
                records.append(dict(case=case.name,pose=name,t_s=q[i,0],finger=m.body(j).name,D_mm=D_i,
                       observed_setback_mm=shift,legacy_radial_gap_mm=a,r2_radial_gap_mm=b,
                       difference_mm=b-a if a is not None and b is not None else None,unchanged_sleeve_origin_gap_mm=exact,
                       legacy_sleeve_crosses=bool(statuses[0]),r2_sleeve_crosses=bool(statuses[1]),same_origin_crosses=bool(statuses[2]),
                       crosses_plug_shell=bool(touch_core),crosses_back_ring=bool(touch_lock),crosses_receptacle=bool(touch_s20)))
        reports.append(dict(case=case.name,n=samples,min_tip_z_mm=min_tip,deepest_mm=float(D.max())))
        print(case.name,samples,len(tests),round(min_tip,4),round(time.time()-t0,2),flush=True)
    table('法兰平面.csv',limits);table('三指同姿态.csv',records)
    valid=[float(i['difference_mm'])for i in records if i['difference_mm']is not None]
    audit=dict(conditions=reports,samples=sum(r['n']for r in reports),poses_x_fingers=len(records),bracketed=len(valid),
         legacy_sleeve_crosses=sum(r['legacy_sleeve_crosses']for r in records),r2_sleeve_crosses=sum(r['r2_sleeve_crosses']for r in records),
         r2_no_longer_crosses=sum(r['legacy_sleeve_crosses']and not r['r2_sleeve_crosses'] for r in records),
         same_origin_no_longer_crosses=sum(r['legacy_sleeve_crosses']and not r['same_origin_crosses']for r in records),
         receptacle_crosses=sum(r['crosses_receptacle']for r in records),
         gap_change_mm_percentile_0_5_50_95_100=np.percentile(valid,[0,5,50,95,100]).tolist(),min_tip_plane_mm=min(x['min_tip_z_mm']for x in reports),
         min_link_plane_mm=min(r['min_projected_plane_gap_mm']for r in limits),
         note='Fixed poses only; convex guide for the old nut, full concave CAD triangles for the new nut and finger links. A negative radial gap means overlap at a frozen legacy pose. No measured forces, continuous-time clearance, or closed-loop claims.')
    (out/'复核.json').write_text(json.dumps(audit,indent=2));print(audit)
if __name__=='__main__':main(Path(sys.argv[1]))
