"""Independent geometry query at each finger's original stage peak.
Retain the contact proxy and the source surfaces as different objects.
No contact history, coefficient or post-release grade is changed here.
"""
from pathlib import Path
import argparse,json,csv,hashlib
import fcl,mujoco as mj,numpy as np,igl
root=Path(__file__).resolve().parents[2]
def read(p):return json.loads(p.read_text())
def sha(p):
    with p.open('rb')as fp:return hashlib.file_digest(fp,'sha256').hexdigest()
def obj(v,f):
    a=fcl.BVHModel();a.beginModel(len(f),len(v));a.addSubModel(np.ascontiguousarray(v,'f8'),np.ascontiguousarray(f,'i4'));a.endModel()
    return fcl.CollisionObject(a)
def probe(p,n,v,f):
    # Unsigned distance, including points near a groove or reentrant edge.
    # A local normal test is recorded separately because a close point can
    # belong to a wall that is parallel to the proposed separation axis.
    v=np.ascontiguousarray(v,'f8');f=np.ascontiguousarray(f,'i4')
    dist,idx,q=igl.point_mesh_squared_distance(np.ascontiguousarray(p[None],'f8'),v,f)
    tri=v[f];a=tri[:,0];b=tri[:,1]-a;c=tri[:,2]-a
    g=np.cross(b,c);P=p-a;den=g@n
    keep=np.where(abs(den)>1.e-11)[0]
    dot=lambda a,b:np.einsum('ij,ij->i',a,b)
    t=-dot(g[keep],P[keep])/den[keep]
    Q=P[keep]+t[:,None]*n
    x=dot(np.cross(Q,c[keep]),g[keep]);y=dot(np.cross(b[keep],Q),g[keep]);s=dot(g[keep],g[keep])
    p1=x/s;p2=y/s
    valid=(p1>=-1.e-9)&(p2>=-1.e-9)&(p1+p2<=1.+1.e-9)
    use=t[valid]
    nearest=float(use[abs(use).argmin()])if len(use)else None
    return float(np.sqrt(dist[0])),nearest
def case(b,run,out):
    conf=read(b/'model_provenance.json');code=conf['target']
    kit=conf['source_nq']==30;version='KCG-L'if kit else'B4'
    h=run.with_name(run.name+'-meter');summary=read(h/'summary.json')
    assert summary['evidence_sha']==sha(run/'result.json')and read(run/'input.json')['source']['finish/plant.hpp']==sha(b/'finish/plant.hpp')
    if 'finish'not in summary['stages']:
        print(run.name,'no rotation data');return
    m=mj.MjModel.from_binary_path(str(run/'start/live.mjb'));d=mj.MjData(m)
    assert m.nq==conf['source_nq'] and m.ngeom==conf['solver']['ngeom']
    with np.load(run/'start/carry.npz',allow_pickle=False) as initial:
        mj.mj_setState(m,d,initial['live'],mj.mjtState.mjSTATE_INTEGRATION)
    start=d.qpos.copy()
    frames=np.memmap(run/'finish/trajectory.csv.poses',mode='r',dtype='<f8').reshape(-1,m.nq+1)
    loads=np.memmap(h/'2.f64',mode='r',dtype='<f8').reshape(-1,22)
    assert len(frames)==len(loads)and sha(h/'2.f64')==summary['stages']['finish']['file_sha256']
    R=m.body('ring').id
    filename=b/'data/surfaces.npz';src=np.load(filename,allow_pickle=False)
    cad=root.parent/('TE-D38999-J35-M3/模型/表面/M3_contact.npz'if code=='TE'else'J599-S3/模型/表面/J599_contact.npz')
    with np.load(cad,allow_pickle=False)as base:
        rv=base['nut_v'].astype(float);rf=base['nut_f'];ring=obj(rv,rf)
    assert rv[:,2].min()>0. and src['nut_v'][:,2].max()<0.
    # Only the independent CAD mesh is in the pre-conversion frame.
    assert np.allclose(src['nut_v'][:,2].max(),-rv[:,2].min()-.5,atol=.002)
    result=[];shapes={}
    assert sha(b/'data/grasp.xml')==conf['diff']['data/grasp.xml']['output']
    if kit:assert read(run/'harness.json')['kit_order']==[3,2,1]
    # A ray tangent to a wall may first intersect the far side. Its
    # distance is logged but never used as a local gap or a stored force.
    for i in range(3):
        j=int(np.argmax(loads[:,4+6*i]));fmax=float(loads[j,4+6*i]);time=loads[j,0]
        assert summary['stages']['finish']['per_finger_normal_peaks_N'][i]==fmax
        d.qpos[:]=frames[j-1,1:]if j else start
        mj.mj_fwdPosition(m,d)
        rot=d.xmat[R].reshape(3,3)@np.diag([-1.,1.,-1.])
        def to_cad(x):return (x-d.xpos[R])@rot-[0.,0.,.5]
        source={};pairs=[];other=[]
        for c in d.contact:
            a,z=map(int,c.geom);tip='f'+str(i+1)
            if m.geom(z).name.startswith(tip):a,z=z,a;sgn=-1.
            else:sgn=1.
            if not m.geom(a).name.startswith(tip)or c.dist>0:continue
            if m.geom_bodyid[z]!=R:
                other.append([m.geom(a).name,m.geom(z).name]);continue
            body=int(m.geom_bodyid[a]);name=m.body(body).name
            key=('finger_'if kit else'link_')+name
            T=d.xmat[body].reshape(3,3);h0=d.xpos[body]
            if name not in source:
                if name not in shapes:shapes[name]=(src[key+'_v'].astype(float),src[key+'_f'])
                P,F=shapes[name]
                hand=obj(to_cad(P@T.T+h0),F)
                hit=fcl.collide(hand,ring,fcl.CollisionRequest(num_max_contacts=1),fcl.CollisionResult())
                dist=0. if hit else fcl.distance(hand,ring,fcl.DistanceRequest(),fcl.DistanceResult())
                source[name]=dict(hand_vertices=len(P),hand_triangles=len(F),ring_triangles=len(rf),triangle_cross=bool(hit),min_surface_distance_mm=float(dist))
            n=c.frame[:3]*sgn
            hp=(c.pos-.5*c.dist*n-h0)@T;bp=to_cad(c.pos+.5*c.dist*n)
            P,F=shapes[name]
            hf,u=probe(hp,n@T,P,F);sp,w=probe(bp,n@rot,rv,rf)
            local=None if u is None or w is None else float(c.dist+w-u)
            item=dict(finger_geom=m.geom(a).name,ring_geom=m.geom(z).name,body=name,
                compact_gap_mm=float(c.dist),hand_distance_mm=hf,ring_distance_mm=sp,
                hand_normal_intersection_mm=u,ring_normal_intersection_mm=w,nearest_ray_offset_difference_mm=local)
            if not kit:
                with np.load(b/'replay/meshes'/(name+'.npz'),allow_pickle=False)as display:
                    item['draw_distance_mm']=probe(hp,n@T,display['v'],display['t'])[0]
            pairs.append(item)
        result.append(dict(index=j,time_s=time,simulation_digit=i+1,kit_digit=3-i if kit else None,
           force_N=fmax,pairs=pairs,other=other,whole_surface=source))
    rec=dict(label=run.name,hand=version,model=code,assembly=summary['outcome'],model_sha=sha(b/'model_provenance.json'),
        source_mesh=sha(filename),sleeve_mesh=sha(cad),sensor=sha(h/'2.f64'),result_sha=summary['evidence_sha'],individual_maxima=result)
    out.mkdir(exist_ok=True,parents=True)
    (out/(run.name+'.json')).write_text(json.dumps(rec,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    entries=[a for j in result for a in j['pairs']]
    print(run.name,[round(i['force_N'],2)for i in result],len(entries),max([round(a['hand_distance_mm'],5) for a in entries]or[0]),
          sum(not a['triangle_cross'] for i in result for a in i['whole_surface'].values()),flush=True)
    src.close();return rec
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('model',type=Path);p.add_argument('run',type=Path)
    p.add_argument('--out',type=Path,default=root/'验证/平衡/指端几何')
    x=p.parse_args();case(x.model.resolve(),x.run.resolve(),x.out)
