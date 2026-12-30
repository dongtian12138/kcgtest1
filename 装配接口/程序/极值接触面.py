"""Independent geometric check for contact at the largest normal-force tick.
MuJoCo does the pose update only. Verify convex overlap by the separating
planes of the Minkowski difference of two meshes, then compare the ring
contact point with the separately tessellated CAD surface.
"""
import json,numpy as np,sys,os,math
from pathlib import Path
import mujoco as mj
from scipy.spatial import ConvexHull
import trimesh
from 峰值 import read,digest
base=Path(__file__).resolve().parents[1]
def test(build,trial,out=None):
    meta=read(build/'model_provenance.json')
    tag=meta['target'];G=base.parent/('TE-D38999-J35-M3'if tag=='TE'else 'J599-S3' if 'observed_turn'in meta else 'J599-R2')/'模型'
    assert digest(G/'spec.json')==meta['law']['config']
    cad=G/'表面'/('M3_contact.npz' if tag=='TE'else'J599_contact.npz')
    with np.load(cad)as src:body=trimesh.Trimesh(vertices=src['nut_v'].astype(float),faces=src['nut_f'],process=False)
    raw=trial/'finish/trajectory.csv.poses'
    m=mj.MjModel.from_binary_path(str(trial/'start/live.mjb'));data=mj.MjData(m)
    with np.load(trial/'start/carry.npz')as u:mj.mj_setState(m,data,u['live'],mj.mjtState.mjSTATE_INTEGRATION)
    q=np.memmap(raw,mode='r',dtype='<f8').reshape(-1,m.nq+1)
    meter=trial.with_name(trial.name+'-meter')
    f=np.memmap(meter/'2.f64',mode='r',dtype='<f8').reshape(-1,22)
    assert len(q)==len(f)and np.max(abs(q[:,0]-f[:,0]))<2e-8
    F=f[:,4:].reshape(-1,3,6)
    i,finger=np.unravel_index(F[:,:,0].argmax(),F.shape[:2])
    assert i>4 and len(q)-i>5
    R=m.body('ring').id
    geom=[j for j in range(m.ngeom)if m.geom_bodyid[j]==R]
    tip=[j for j in range(m.ngeom)if m.geom(j).name.startswith('f'+str(finger+1))]
    pairs=[(a,b)for a in tip for b in geom if (m.geom_contype[a]&m.geom_conaffinity[b])or(m.geom_contype[b]&m.geom_conaffinity[a])]
    assert len(pairs)>0
    local={}
    for z in set(k for p in pairs for k in p):
        assert m.geom_type[z]==mj.mjtGeom.mjGEOM_MESH and m.geom_margin[z]==0.
        k=m.geom_dataid[z];p=m.mesh_vertadr[k];v=m.mesh_vert[p:p+m.mesh_vertnum[k]].astype(float)
        local[z]=v[ConvexHull(v).vertices]
    rows=[]
    tiporder=int(finger+1)if m.nq==24 else 3-int(finger)
    print(tag,trial.name,len(geom),len(tip),len(pairs),int(i),int(finger+1),tiporder,float(F[i,finger,0]),flush=True)
    for rel in [-2,-1,0,1,2,3]:
        j=i+rel
        data.qpos[:]=q[j-1,1:]
        mj.mj_fwdPosition(m,data)
        ctr=data.xpos[R].copy();rot=data.xmat[R].reshape(3,3).copy()
        def sleeve(x):
            return (x-ctr)@rot*[-1.,1.,-1.]-[0.,0.,.5]
        P={};mn={};mx={}
        for z,v in local.items():
            x=v@data.geom_xmat[z].reshape(3,3).T+data.geom_xpos[z]-ctr
            P[z]=x;mn[z]=x.min(0);mx[z]=x.max(0)
        pairs_found={}
        for c in data.contact:
            a,b=c.geom
            if m.geom_bodyid[a]==R:a,b,sg=b,a,1.
            else:sg=-1.
            if a in tip and b in geom:
                n=c.frame[:3]*sg
                pt=sleeve(c.pos-.5*n*c.dist)
                nr=n@rot*[-1.,1.,-1.];ang=np.arctan2(pt[1],pt[0]);radius=np.hypot(*pt[:2])
                y=radius*np.sin((ang+np.pi/8)%(np.pi/4)-np.pi/8)
                u=np.array([np.cos(ang),np.sin(ang)])
                pairs_found.setdefault((a,b),[]).append(dict(gap_mm=float(c.dist),point_mm=pt.tolist(),
                      radius_mm=float(radius),local_transverse_mm=float(y),radial=float(nr[:2]@u),
                      tangential=float(nr[1]*u[0]-nr[0]*u[1]),axial=float(nr[2])))
        entries=[];checked=0;box=0;closest=np.inf
        for a,b in pairs:
            g=max((mn[a]-mx[b]).max(),(mn[b]-mx[a]).max())
            if g>0. and (a,b) not in pairs_found:box+=1;closest=min(closest,g);continue
            A=P[a];B=P[b]
            # Projection onto every facet normal of conv(A-B); this is exact
            # for penetration. A positive value bounds separation from below.
            diff=(A[:,None,:]-B[None,:,:]).reshape(-1,3)
            poly=ConvexHull(diff)
            gap=float(poly.equations[:,3].max());checked+=1;closest=min(closest,gap)
            if (a,b)in pairs_found or gap<=0.:
                entries.append(dict(finger=m.geom(a).name,sleeve=m.geom(b).name,gap_bound_mm=gap,
                    section=m.geom(b).id,collision=pairs_found.get((a,b),[])))
        assert checked+box==len(pairs)
        r=dict(index=int(rel),end_time_s=float(f[j,0]),normal_N=float(F[j,finger,0]),resultant_N=float(F[j,finger,3]),
          torque_Nmm=float(F[j,finger,4]),separated_by_box=box,checked_convex=checked,minimum_gap_bound_mm=float(closest),pairs=entries)
        rows.append(r)
        print(rel,round(r['normal_N'],4),checked,round(float(closest)*1000.,6),[(a['sleeve'],len(a['collision']))for a in entries][:4],flush=True)
    points=[u for r in rows for v in r['pairs']for u in v['collision']]
    if points:
        hit,dist,face=trimesh.proximity.closest_point(body,np.array([a['point_mm']for a in points]))
        for e,s,z in zip(points,dist,face):
            e.update(distance_to_CAD_mm=float(s),triangle=int(z))
    out=out or base/'验证/极值面';out.mkdir(exist_ok=True)
    record=dict(trial=trial.name,model=tag,peak_index=int(i),peak_finger_engine=int(finger+1),
       peak_finger_kit_if_L=tiporder if m.nq==30 else None,comparable_pairs=len(pairs),
       nominal_clock_hz=round(1./f[i,1]),CAD_sha256=digest(cad),rows=rows)
    (out/(trial.name+'.json')).write_text(json.dumps(record,indent=2,allow_nan=False))
if __name__=='__main__':
    import argparse
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('build',type=Path);a.add_argument('trial',type=Path)
    a.add_argument('--out',type=Path)
    v=a.parse_args();test(v.build,v.trial,v.out)
