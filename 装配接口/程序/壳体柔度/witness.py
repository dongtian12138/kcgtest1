"""Recover the original support coordinates and perform a directional
translation test using FCL on independent objects for all three starts."""
from pathlib import Path
import argparse,numpy as np,hashlib,subprocess as sp,tempfile,json
import fcl
here=Path(__file__).resolve().parent;V=here.parents[1]/'验证/压力'
def read(p):return json.loads(p.read_text())
def digest(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def objects(binary):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    solids=[]
    with binary.open('rb')as f:
        for _ in range(2):
            n,m=map(int,np.fromfile(f,'<i4',2))
            pts=np.fromfile(f,'<f8',3*n).reshape(n,3)
            cells=np.fromfile(f,'<i4',3*m).reshape(m,3)
            ed=np.sort(np.stack((cells,cells[:,[1,2,0]]),2).reshape(-1,2),1)
            edges,counts=np.unique(ed,axis=0,return_counts=True)
            assert np.all(counts==2)
            G=coo_matrix((np.ones(len(edges)),tuple(edges.T)),(n,n))
            count,parts=connected_components(G,directed=False)
            assert count==3 and np.array_equal(parts,np.repeat(np.arange(3),n//3))
            group=[]
            for k in range(3):
                sel=parts[cells[:,0]]==k
                assert np.all(parts[cells[sel]]==k)
                tri=cells[sel]-k*(n//3);v=pts[parts==k]
                assert len(tri)==m//3
                q=fcl.BVHModel();q.beginModel(len(tri),len(v));q.addSubModel(v,tri);q.endModel()
                group.append(fcl.CollisionObject(q))
            solids.append(group)
        assert not f.read()
    return solids
def shifted_pair(items,t,shift):
    q=t[:9].reshape(3,3).T
    for v in items[0]:v.setTransform(fcl.Transform(np.ascontiguousarray(q),np.ascontiguousarray(t[9:]-shift)))
    return [(i,j)for i,a in enumerate(items[0])for j,b in enumerate(items[1])
       if fcl.collide(a,b,fcl.CollisionRequest(),fcl.CollisionResult())>0]
def query(asset,poses,depth):
    with tempfile.TemporaryDirectory()as d:
        exe=Path(d)/'probes'
        sp.run(['g++','-O3','-std=c++17','-ffp-contract=off','-I'+str(asset/'finish'),str(here/'witness.cpp'),'-o',str(exe)],check=True)
        text=sp.check_output([str(exe),str(asset/'finish/socket.bin'),str(depth)],input=np.asarray(poses,'<f8').tobytes()).decode()
    result=[]
    for line in text.splitlines():
        v=np.fromstring(line,sep=' ');result.append((v[:3],v[3:].reshape(-1,13)))
    assert len(poses)==len(result)
    return result
def supports(t,x):
    row=[]
    for r in x:
        u,v,n=r[4:7],r[7:10],r[10:13]
        assert np.linalg.norm(u-v+n*r[3])<1.e-10 and abs(np.linalg.norm(n)-1.)<1.e-12
        S=t[:9].reshape(3,3).T
        row.append(dict(approach_mm=-r[3],S20_housing=[((u-t[9:])@S).tolist(),(-n@S).tolist()],
         P26_coupling_ring=[(v*[-1,1,-1]-[0.,0.,.5]).tolist(),(n*[-1,1,-1]).tolist()]))
    return row
def mounts(run,summary):
    import mujoco as mj
    m=mj.MjModel.from_binary_path(str(run/'start/live.mjb'));d=mj.MjData(m)
    with np.load(run/'start/carry.npz',allow_pickle=False) as u:mj.mj_setState(m,d,u['live'],mj.mjtState.mjSTATE_INTEGRATION)
    source=run/'finish/trajectory.csv.poses';assert digest(source)==summary['pose_sha']
    q=np.memmap(source,mode='r',dtype='<f8').reshape(-1,25)
    d.qpos[:]=q[-2,1:];mj.mj_fwdPosition(m,d)
    selected={}
    for c in d.contact:
        names=[m.geom(i).name for i in c.geom]
        bodies=[m.body(m.geom_bodyid[x]).name for x in c.geom]
        if 'pilot'in names and 'socket'in bodies:k='pilot';b=d.body('socket')
        elif 'ring'in bodies and any(s.startswith('f')for s in names):
            k=next(s[:2]for s in names if s.startswith('f'));b=d.body('ring')
        else:continue
        pt=(c.pos-b.xpos)@b.xmat.reshape(3,3)
        if k!='pilot':pt=pt*[-1,1,-1]-[0,0,.5]
        if k not in selected or selected[k]['dist']>c.dist:selected[k]=dict(geom=names,dist=c.dist,point_mm=pt.tolist())
    pts=np.array([selected[v]['point_mm']for v in ('pilot','f1','f2','f3')])
    assert np.allclose(pts,[[-10.6941,14.4409,-8.2379],[-10.3433,-21.3771,15.8795],
            [-17.2093,15.7933,17.2214],[21.502,10.0814,15.8795]],atol=.00006,rtol=0.)
    return dict(time_s=float(q[-2,0]),pose_sha=summary['pose_sha'],mode='last integrated pre-step, deepest by gap',points=selected)
def verify(asset,out,run):
    src=V/'起牙/中止姿态.json';trial=read(src)
    t=np.array(trial['positions'][-1]['ring_from_socket'])
    nominal,=query(asset,[t],.020);ext,=query(asset,[t],.080)
    base=read(here/'contacts.json');actual=supports(t,nominal[1])
    assert len(actual)==len(base)==2 and len(ext[1])==3
    for a,b in zip(base,actual):
        for key in a:assert np.allclose(a[key],b[key],rtol=0.,atol=1.e-8)
    geo=asset/'finish/socket.bin';g=objects(geo)
    assert digest(geo)==read(V/'逐步/C_2034_edge.json')['model_files']['finish/socket.bin']
    pairs=shifted_pair(g,t,0.);assert len(pairs)==2
    dirs=[]
    for r in ext[1]:
        d=-r[3];n=r[10:13];eps=1.e-7
        prior=shifted_pair(g,t,n*(d-eps));after=shifted_pair(g,t,n*(d+eps))
        changed=list((set(prior)-set(after))&set(pairs))
        assert len(changed)==1
        key=changed[0]
        lo=0.;hi=d+.0002
        for _ in range(27):
            mid=(lo+hi)/2
            if key in shifted_pair(g,t,n*mid):lo=mid
            else:hi=mid
        assert abs(lo-d)<1.e-7
        dirs.append(dict(A_B_zero_based=list(key),solver_mm=d,FCL_mm=lo,normal=n.tolist(),
            feature=[int(x)for x in r[:3]],intersects_before=prior,intersects_after=after))
    moved=np.array([min(x['FCL_mm']for x in dirs if x['A_B_zero_based']==list(k)) for k in pairs])
    assert np.allclose(sorted(moved),sorted(-nominal[1][:,3]),rtol=0.,atol=1.e-7)
    rec=dict(geometry_sha=digest(geo),snapshot_sha=digest(src),localized_pairs=pairs,
         directions=dirs,primary_mm=-nominal[0][0],wide_raw_mm=-ext[0][0],contacts_mm=actual,
         notice='Only candidate directions. No claim of globally shortest separation or measured pressure.')
    out.mkdir(exist_ok=True,parents=True)
    (out/'方向核查.json').write_text(json.dumps(rec,indent=2)+'\n')
    if run:(out/'支撑位置.json').write_text(json.dumps(mounts(run,trial),indent=2)+'\n')
    print('FCL probes',len(pairs),len(dirs),moved)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('build',type=Path);p.add_argument('--run',type=Path)
    p.add_argument('--out',type=Path,default=V/'壳体');z=p.parse_args();verify(z.build,z.out,z.run)
