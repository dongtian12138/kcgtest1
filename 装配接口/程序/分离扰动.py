"""Perturb a recorded contact, then permute the three geometrically identical
starts. Probe every pose with FCL, independently of contact-bin membership.
Positions are generic stress cases, not additional observations from the user.
"""
from 分离验证 import (root,dest,read,digest,compile_tool,fcl_probe,objects,emit,
    Rotation,Path,np,sys,json,tempfile,argparse,fcl)
def alter(t,translation,rv):
    Q=Rotation.from_rotvec(rv).as_matrix()
    return np.r_[(t[:9].reshape(3,3)@Q).ravel(),(t[9:]-translation)@Q]
def permute(t,Q):
    return np.r_[(Q@t[:9].reshape(3,3)@Q.T).ravel(),Q@t[9:]]
def perturbation_set(ref):
    rng=np.random.default_rng(356321);per=320
    base=np.linspace(0,len(ref)-1,per,dtype=int)
    shift=rng.normal(0.,1.,(per,3));shift/=np.linalg.norm(shift,axis=1)[:,None]
    shift*=rng.uniform(0.,.028,size=(per,1))
    rv=rng.normal(0.,1.,(per,3));rv/=np.linalg.norm(rv,axis=1)[:,None]
    rv*=np.radians(rng.uniform(0.,.05,size=(per,1)))
    # Amplitude is bounded so a transformed point moves less than
    # 0.028 + 24 * 0.05 deg in radians, within the independent search domain.
    frames=np.array([alter(ref[i],d,r)for i,d,r in zip(base,shift,rv)])
    return frames
def test(build,out):
    data=dest/'交界位姿.npz';ref=np.load(data,allow_pickle=False)['frame']
    frames=perturbation_set(ref);per=len(frames);base=np.linspace(0,len(ref)-1,per,dtype=int)
    src=build/'finish/socket.bin';objs=objects(src)
    obs=None;checks=[]
    with tempfile.TemporaryDirectory()as tmp:
        apply=compile_tool(build,tmp)
        for k in range(3):
            Q=Rotation.from_euler('z',k*120.,degrees=True).as_matrix()
            x=np.array([permute(t,Q)for t in frames]);a,b=(2+k)%3,(-k)%3
            q=apply(x,a,b)
            if obs is None:obs=q
            for j,t in enumerate(x):
                d=q[j,0];n=q[j,1:4]
                if d>0.:
                    status=fcl_probe(objs,t,a,b,n,d)
                    assert status==[True,True,False],(k,j,d,status)
                    rn=np.linalg.norm(n-Q@obs[j,1:4])
                    rp=np.linalg.norm(q[j,4:7]-Q@obs[j,4:7])
                else:
                    A=objs[0][a];B=objs[1][b]
                    A.setTransform(fcl.Transform(np.ascontiguousarray(t[:9].reshape(3,3).T),np.ascontiguousarray(t[9:])))
                    assert not fcl.collide(A,B,fcl.CollisionRequest(),fcl.CollisionResult()),(k,j)
                    rn=rp=0.
                checks.append(dict(angle=k*120,frame=int(base[j]),start_A=a,start_B=b,overlap_mm=d,
                  delta_distance_mm=abs(d-obs[j,0]),delta_direction=rn,delta_point_mm=rp,
                  planes=int(q[j,7]),residual_mm=q[j,8],twist_per_n_mm=q[j,9],arm_mm=abs(q[j,15]),
                  branches=int(q[j,13]),FCL=True))
    out.mkdir(exist_ok=True,parents=True)
    emit(out/'起头换位.csv',checks)
    doc=dict(frame_sha=digest(data),geometry_sha=digest(src),samples=per,translation_mm=.028,rotation_deg=.05,
       N=len(checks),disjoint=int(sum(x["overlap_mm"]==0 for x in checks)),
       contacts=int(sum(x["overlap_mm"]>0 for x in checks)),verified=sum(x['FCL']for x in checks),
       **{k:float(max(v[k]for v in checks))for k in ['delta_distance_mm','delta_direction','delta_point_mm','residual_mm','twist_per_n_mm','arm_mm','branches']})
    print(doc,flush=True)
    assert doc['delta_distance_mm']<1.e-7
    (out/'起头换位.json').write_text(json.dumps(doc,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('build',type=Path)
    p.add_argument('--out',type=Path,default=dest);a=p.parse_args();test(a.build,a.out)
