"""Recreate the archived missed-groove geometry at the same kinematic instant.
A counterexample is an offline query. No pose is used as a new trial input.
"""
from pathlib import Path
import argparse,json,numpy as np,mujoco as mj,fcl,sys,hashlib
from scipy.spatial import ConvexHull
base=Path(__file__).resolve().parents[1];sys.path.insert(0,str(base/'程序/实手'))
from 触面读回 import read,sha,obj

def test(model,state):
    m=mj.MjModel.from_xml_path(str(model/'data/grasp.xml'));d=mj.MjData(m)
    assert m.nq==30 and state.shape==(31,)
    d.qpos[:]=state[1:]
    mj.mj_fwdPosition(m,d)
    foot=m.body('f2Link2').id;shaft=m.body('instrumented_tool').id
    def part(i):
        q=m.geom(i);k=int(q.dataid[0]);idx=m.mesh_vertadr[k]
        V=m.mesh_vert[idx:idx+m.mesh_vertnum[k]].astype('d')
        X=V@d.geom_xmat[i].reshape(3,3).T+d.geom_xpos[i]
        return X,ConvexHull(X).simplices
    finger=[i for i in range(m.ngeom)if m.geom_bodyid[i]==foot and m.geom_contype[i]==2]
    plug=[i for i in range(m.ngeom)if m.geom_bodyid[i]==shaft and m.geom_contype[i]==4]
    def nearest(g,h):
        a,b=obj(*g),obj(*h)
        hit=fcl.collide(a,b,fcl.CollisionRequest(num_max_contacts=1),fcl.CollisionResult())
        return 0. if hit else fcl.distance(a,b,fcl.DistanceRequest(),fcl.DistanceResult())
    # Coordinates of complete rigid groups.
    with np.load(model/'data/surfaces.npz',allow_pickle=False)as pic:
        v=pic['finger_f2Link2_v'].astype(float)@d.xmat[foot].reshape(3,3).T+d.xpos[foot]
        t=pic['finger_f2Link2_f'];h=pic['body_v'].astype(float)*[-1.,1.,-1.]
        u=h@d.xmat[shaft].reshape(3,3).T+d.xpos[shaft]
        f=pic['body_f'].astype('i')
        # In any closest pair nearer than 1 mm the triangle of the shell
        # must overlap the expanded global box of the distal finger.
        a=(v.min(0)-1.);b=(v.max(0)+1.);ok=np.ones(len(f),bool)
        for j in range(3):
            x=u[f,j]
            ok&=(x.max(1)>=a[j])&(x.min(1)<=b[j])
        kept,index=np.unique(f[ok].ravel(),return_inverse=True)
        whole=nearest((v,t),(u[kept],index.reshape(-1,3)))
        assert whole<1.
    contacts=[]
    for c in d.contact:
        if {int(m.geom_bodyid[g]) for g in c.geom}=={foot,shaft}:
            contacts.append(dict(bodies=[m.geom(i).name for i in c.geom],dist_mm=float(c.dist)))
    pairs=[];limit=1.
    a=[part(x)for x in finger];b=[part(y)for y in plug]
    for g,i in zip(a,finger):
        G=g[0];lo=G.min(0)-limit;hi=G.max(0)+limit
        for h,j in zip(b,plug):
            H=h[0]
            if np.any(H.max(0)<lo)or np.any(H.min(0)>hi):continue
            r=nearest(g,h)
            pairs.append((float(r),m.geom(i).name,m.geom(j).name))
    r,i,j=min(pairs);assert r<1.
    return dict(build=sha(model/'model_provenance.json'),scalar_type='mm',detail_gap=whole,geom_contacts=contacts,
        hull_gap=r,closest=[i,j],checked=len(pairs),excluded=len(a)*len(b)-len(pairs),exclusion_bound=limit)
def run(a):
    t=a.trial;pre=t/'pickup/coordinates.npz';aux=t.with_name(t.name+'-meter')
    summary=read(aux/'summary.json')
    assert sha(t/'result.json')==summary['evidence_sha']
    signal=np.memmap(aux/'0.f64','<f8','r').reshape(-1,22)
    assert sha(aux/'0.f64')==summary['stages']['transfer']['file_sha256']
    k=int(signal[:,10].argmax())
    with np.load(pre,allow_pickle=False)as z:
        state=np.vstack([z['stage_'+str(j)][:,:31]for j in range(len(z.files))])[k]
    assert abs(state[0]+signal[k,1]-signal[k,0])<1.e-7
    assert sha(a.old/'data/grasp.xml')==read(t/'input.json')['source']['data/grasp.xml']
    assert sha(a.new/'data/surfaces.npz')==sha(a.old/'data/surfaces.npz')
    rec=dict(trial=t.name,tick=k,source=sha(pre),result=summary['evidence_sha'],precontact_state=state.tolist(),
             original_peak_N=float(signal[k,10]),original=test(a.old,state),replacement=test(a.new,state))
    first=rec['original'];next=rec['replacement']
    assert first['geom_contacts']and first['hull_gap']==0 and abs(first['detail_gap']-next['detail_gap'])<1.e-8
    print(t.name,k,first['geom_contacts'],first['detail_gap'],next['hull_gap'],next['geom_contacts'],flush=True)
    a.out.parent.mkdir(exist_ok=True,parents=True)
    a.out.write_text(json.dumps(rec,indent=2,ensure_ascii=False)+'\n')
if __name__=='__main__':
    if not __debug__:raise SystemExit('checks require enabled assertions')
    p=argparse.ArgumentParser(description=__doc__)
    for s in ('old','new','trial'):p.add_argument(s,type=Path)
    p.add_argument('--out',type=Path,default=base/'验证/尾牙/尾部量规/装前反例.json')
    run(p.parse_args())
