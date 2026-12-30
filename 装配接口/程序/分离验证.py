"""Independent separation and work audit for the captured corner case.
The pose collection is fixed. The finite differences are taken before any
integrator advances. Results never enter a ground run or affect grading.
"""
import csv,json,sys,os,subprocess as sp,tempfile,argparse,numpy as np
from pathlib import Path
from scipy.spatial.transform import Rotation
from 壳体柔度.witness import objects,digest,read,fcl
root=Path(__file__).resolve().parents[1];dest=root/'验证/压力/最小分离'
def compile_tool(build,tmp):
    tool=Path(tmp)/'exit'
    sp.run(['g++','-std=c++17','-O3','-ffp-contract=off','-I'+str(build/'finish'),
         '-I'+str(root/'模型'),str(Path(__file__).with_suffix('.cpp')),'-o',str(tool)],check=True)
    def apply(frames,a=2,b=0):
        t=np.ascontiguousarray(frames,dtype='<f8').reshape(-1,12)
        u=sp.check_output([str(tool),str(build/'finish/socket.bin'),str(a),str(b)],input=t.tobytes())
        results=np.fromstring(u.decode(),sep=' ').reshape(-1,16)
        assert len(results)==len(t)and np.isfinite(results).all()
        return results
    return apply
def emit(p,rows):
    with p.open('w',encoding='utf-8-sig')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
def collect(trial,output):
    # The first uninterrupted event at the old 20 um limit. Include the
    # step where the supporting edge disappears, even though it is wrong.
    src=trial.with_name(trial.name+'-meter')/'checked.f64'
    a=np.fromfile(src,dtype='<f8').reshape(-1,18)
    assert len(a)>=10716 and np.all(abs(np.diff(a[:10716,0])-1./7680)<1.e-9)
    x=a[:10716]
    assert x[-1,3]==0. and x[-2,3]==1. and x[-1,2]-x[-2,2]>.009
    np.savez_compressed(output,t=x[:,0],old=x[:,2],wide=x[:,1],frame=x[:,6:])
def perturb(t,j,delta):
    x=t.copy()
    if j<3:x[9+j]-=delta
    else:
        Q=Rotation.from_rotvec(np.eye(3)[j-3]*delta).as_matrix()
        x[:9]=(t[:9].reshape(3,3)@Q).ravel()
        x[9:]=t[9:]@Q
    return x
def fcl_probe(objs,t,a,b,n,d):
    A=objs[0][a];B=objs[1][b]
    def hit(z):
        A.setTransform(fcl.Transform(np.ascontiguousarray(t[:9].reshape(3,3).T),np.ascontiguousarray(t[9:]-z*n)))
        return bool(fcl.collide(A,B,fcl.CollisionRequest(),fcl.CollisionResult()))
    assert d>0 and abs(n@n-1)<1.e-7
    # A symmetric interval around contact, not a displacement applied to dynamics.
    eps=min(d*.1,1.e-7)
    return [hit(v)for v in (0.,d-eps,d+eps)]
def work(apply,indices,frames,res,k):
    cases=[]
    for i in indices:
        for dx in (2.e-6,2.e-7,2.e-8):
            for j in range(6):
                h=dx if j<3 else dx/21.
                cases.append((int(i),j,h))
    u=apply([perturb(frames[i],j,s*h)for i,j,h in cases for s in (-1.,1.)])
    vv=u[:,0].reshape(-1,2)
    rows=[]
    for (i,j,h),(lo,hi) in zip(cases,vv):
        d=res[i,0];n=res[i,1:4];p=res[i,4:7];force=k*d*n
        gives=np.r_[force,np.cross(p,force)+res[i,15]*force][j]
        reference=k*(lo**2-hi**2)/(4*h)
        rows.append(dict(frame=i,normals=int(res[i,7]),coordinate=['x','y','z','wx','wy','wz'][j],
             step_mm_or_rad=h,model_force_or_moment=gives,energy_derivative=reference,abs_error=abs(gives-reference)))
    return rows
def verify(build,out=dest,archive=None):
    archive=archive or dest/'交界位姿.npz';v=np.load(archive,allow_pickle=False);frames=v['frame']
    src=build/'finish/socket.bin';base=read(root/'验证/压力/逐步/C_2034_edge.json')
    assert digest(src)==base['model_files']['finish/socket.bin']
    k=read(build/'model_provenance.json')['metal_law']['thread_N_per_mm_per_turn']/12.
    objs=objects(src)
    with tempfile.TemporaryDirectory()as tmp:
        apply=compile_tool(build,tmp);q=apply(frames);d=q[:,0]
        assert len(q)==10716 and np.all(d>0.)
        assert np.max(abs((q[:,1:4]**2).sum(1)-1))<1.e-10
        diff=d-v['old'];j=int(np.argmax(abs(diff)))
        assert j==len(q)-1 and max(abs(diff[:j]))<1.e-9
        assert q[j,7]==2 and q[j-1,7]==1
        # The change in Euclidean distance to any closed set cannot exceed
        # relative motion. Bound each transformed point of A by the observed
        # translation and rotation. The entire solid is within 24 mm.
        vec=frames[:,:9].reshape(-1,3,3)
        with src.open('rb')as f:
            cnt=int(np.fromfile(f,'<i4',2)[0])
            radius=float(np.linalg.norm(np.fromfile(f,'<f8',3*cnt).reshape(cnt,3),axis=1).max())
        relative=np.linalg.norm(np.diff(frames[:,9:],axis=0),axis=1)+radius*np.linalg.norm(np.diff(vec,axis=0),ord=2,axis=(1,2))
        assert np.max(abs(np.diff(d))-relative)<1.e-9
        sample=np.unique(np.r_[np.linspace(0,len(frames)-1,65).astype(int),np.argmax(d),528,5974,j-2,j-1,j])
        checks=[]
        for i in sample:
            flag=fcl_probe(objs,frames[i],2,0,q[i,1:4],d[i]);assert flag==[True,True,False],(i,flag)
            checks.append(dict(frame=int(i),time_s=v['t'][i],old_um=v['old'][i]*1.e3,
                nearest_um=1.e3*d[i],min_branches=q[i,13],active_planes=q[i,7],points_error_mm=q[i,8],
                unit_force_couple_mm=q[i,9],FCL_before=flag[0],FCL_below=flag[1],FCL_above=flag[2]))
        ids=np.unique(np.r_[sample[::4],j-2,j-1,j,528,5974])
        tests=work(apply,ids,frames,q,k)
    emit(out/'逐点分离.csv',checks);emit(out/'变位虚功.csv',tests)
    result=dict(geometry=digest(src),input=digest(archive),source=digest(root/'模型/局部分离.hpp'),method='bounded translation in the represented triangular meshes',
      pairs_zero_based=[2,0],rows=len(d),FCL_checks=len(checks),work_count=len(tests),max_branches=int(q[:,13].max()),
      two_planes=int((q[:,7]==2).sum()),largest_drift_um=float(max(abs(diff[:j]))*1000),
      old_jump_um=float((v['old'][j]-v['old'][j-1])*1000),rigid_step_bound_um=float(relative[j-1]*1000),
      old_final_um=float(v['old'][j]*1000),new_final_um=float(d[j]*1000),previous_um=float(d[j-1]*1000),
      new_jump_um=float((d[j]-d[j-1])*1000),geometric_violations=int(np.count_nonzero(abs(np.diff(d))>relative+1.e-9)),
      prior_violations=int(np.count_nonzero(abs(np.diff(v['old']))>relative+1.e-9)),
      point_error_mm=float(max(q[:,8])),unrepresented_couple_per_N_mm=float(max(q[:,9])),
      peak_force_difference_N=max(x['abs_error']for x in tests if len(x['coordinate'])==1),
      peak_moment_difference_Nmm=max(x['abs_error']for x in tests if len(x['coordinate'])==2))
    print(json.dumps(result,indent=2),flush=True)
    (out/'局部核查.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('build',type=Path)
    p.add_argument('--trial',type=Path);p.add_argument('--out',type=Path,default=dest)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    if a.trial:collect(a.trial,a.out/'交界位姿.npz')
    verify(a.build,a.out,a.out/'交界位姿.npz'if a.trial else None)
