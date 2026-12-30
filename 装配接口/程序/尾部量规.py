"""Validate the hand-facing M37x1 and rear notches. Independent formula,
compiled collision hulls and the exported CAD. All dimensions in mm.
"""
import argparse,sys,os,math,csv,json,hashlib
from pathlib import Path
import numpy as np,mujoco as mj
from scipy.spatial import ConvexHull
import trimesh as tm
from trimesh.ray.ray_pyembree import RayMeshIntersector
base=Path(__file__).resolve().parents[1];sys.path.insert(0,str(base))
from 接口几何 import read,sha,Model,meshes,merge
TAU=math.tau
def ray(v,f):
    shape=tm.Trimesh(v,f,process=False)
    return RayMeshIntersector(shape)
def sample(w,p,n):
    out=np.full_like(p,np.nan)
    for j in range(0,len(p),8192):
        sl=slice(j,j+8192)
        d,idx,_=w.intersects_location(p[sl],n[sl],multiple_hits=False)
        out[idx+j]=d
    return out
def body(kit):
    m=mj.MjModel.from_xml_path(str(kit/'data/grasp.xml'));raw=[];key=hashlib.sha256();names=[]
    for i in range(m.ngeom):
        g=m.geom(i)
        if g.name not in ('seat','end','thread_bound')and not g.name.startswith('back_'):continue
        mesh=int(g.dataid[0]);n=m.mesh_vertadr[mesh]
        assert g.bodyid[0]==m.body('instrumented_tool').id and g.contype[0]==4 and g.conaffinity[0]==2
        v=m.mesh_vert[n:n+m.mesh_vertnum[mesh]].astype(float)
        q=np.empty(9);mj.mju_quat2Mat(q,g.quat)
        v=v@q.reshape(3,3).T+g.pos
        raw.append((v,ConvexHull(v).simplices));key.update(g.name.encode());key.update(v.tobytes());names.append(g.name)
    return ray(*merge(raw)),key.hexdigest(),len(names)
def solve(S,Z,angle):
    # At a fixed angle extend a radial line. Nearest helical centre (mod
    # 1 mm) limits the height of a flank. Apply both run-out planes too.
    L=S['plug_length'];R=S['Rrear'];A=S['rear_root_r'];D=R-A;H=S['rear_thread_length']
    gap=Z-(L-S['rear_land']-H);assert S['rear_pitch']==1.
    w=(gap-angle/TAU+.5)%1.-.5
    flank=S['rear_pitch_r']+np.sqrt(3.)*(.25-abs(w))
    rho=np.clip(np.minimum.reduce([flank,A+D*((gap-.065)/.40),A+D*((H-.07-gap)/.53)]),A,R)
    return np.where(gap<0.,R,rho)
def rays(z):
    S=z.S;L=S['plug_length'];E=L-S['rear_land'];rb=S['rear_end_r'];N=S['rear_teeth']
    pts=21.7678 if z.te else z.L['retainer_top']
    phi=TAU*(np.arange(317)+.36)/317
    turn,level=np.meshgrid(phi,pts+(E-pts)*(np.arange(281)+.319)/281)
    a=turn.ravel();Z=level.ravel()
    yield 'thread',a,Z,None,solve(S,Z,a)
    a,Z=np.meshgrid(phi,E+.04+(L-.70-E-.04)*(np.arange(52)+.372)/52)
    yield 'land',a.ravel(),Z.ravel(),None,np.full(a.size,rb)
    phi=TAU*(np.arange(2029)+.271)/2029
    a,r=np.meshgrid(phi,np.linspace(16.04,rb-.042,19))
    a=a.ravel();r=r.ravel()
    near=(a-np.pi/2.)%(TAU/N)-np.pi/N
    height=np.minimum(.7,r*abs(np.sin(near))/np.tan(np.deg2rad(50.)))
    yield 'notches',a,None,r,L-.7+height
def stats(meas,ref):
    ok=np.isfinite(meas);miss=int((~ok).sum())
    if not ok.any():return dict(rows=len(ref),miss=miss)
    dx=1000*(meas[ok]-ref[ok]);ab=abs(dx)
    return dict(rows=len(ref),miss=miss,excess_um=float(dx.max()),deficit_um=float(-dx.min()),
        abs_median_um=float(np.median(ab)),abs_p95_um=float(np.quantile(ab,.95)),abs_max_um=float(ab.max()))
def evaluate(build,previous,where):
    meta=read(build/'model_provenance.json');z=Model.from_build(meta);tag=z.variant
    assert meta['tail_contact']['program']==sha(base/'程序/尾部接触.py')
    assert sha(z.glb)==meta['glb_sha256']and meta['solver']['nq']==meta['source_nq']
    g,cold,n=body(previous);b,h,nnew=body(build)
    assert n==3 and nnew==len(meta['tail_contact']['counts'])
    mesh,=([v,t] for k,v,t in meshes(z.glb)if k=='P26_housing')
    cad=ray(*mesh);summary={};edge=[]
    for group,az,zcoord,r,ref in rays(z):
        radial=np.c_[np.cos(az),np.sin(az),az*0]
        if r is None:
            ro=22*radial;ro[:,2]=zcoord;direction=-radial
            def scalar(q):return np.einsum('ij,ij->i',q,radial)
        else:
            ro=r[:,None]*radial;ro[:,2]=35.;direction=np.tile([0.,0.,-1.],(len(ro),1))
            def scalar(q):return q[:,2]
        readings={k:scalar(sample(tree,ro,direction))for k,tree in [('legacy',g),('new',b),('CAD_surface',cad)]}
        stat={k:stats(q,ref) for k,q in readings.items()}
        stat['new_vs_CAD']=stats(readings['new'],readings['CAD_surface'])
        summary[group]=stat
        print(tag,group,'data',[(k,v['miss'],round(v.get('abs_max_um',-1),4))for k,v in stat.items()],flush=True)
        for idx in sorted(set([int(np.nanargmax(abs(q-ref)))for q in readings.values()]+list(range(0,len(ro),997)))):
            edge.append(dict(zone=group,ray=idx,angle_rad=float(az[idx]),parameter_mm=float((r if r is not None else zcoord)[idx]),
                     ideal=ref[idx],**{k:v[idx] if np.isfinite(v[idx])else''for k,v in readings.items()}))
    where.mkdir(parents=True,exist_ok=True)
    f=where/(tag+'_抽样.csv')
    with f.open('w',encoding='utf-8-sig',newline='')as fp:
        t=csv.DictWriter(fp,fieldnames=list(edge[0]),lineterminator='\n');t.writeheader();t.writerows(edge)
    rec=dict(model=tag,assembly=sha(build/'model_provenance.json'),geometry=h,source=sha(z.glb),previous=cold,
         compiled_pieces=nnew,profiles=summary,table=sha(f),script=sha(Path(__file__)))
    (where/(tag+'.json')).write_text(json.dumps(rec,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
if __name__=='__main__':
    if not __debug__:raise SystemExit('requires enabled checks')
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('model',type=Path);a.add_argument('previous',type=Path)
    a.add_argument('--out',type=Path,default=base/'验证/尾牙/尾部量规')
    p=a.parse_args();evaluate(p.model.resolve(),p.previous.resolve(),p.out)
