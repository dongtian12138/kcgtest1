"""Reuse all forty recorded or counterfactual poses. Include a geometric
upper bound on the smooth pilot even when it lies close to the bore mouth.
"""
from pathlib import Path
import json,csv,sys,numpy as np,mujoco as mj,argparse
from scipy.spatial.transform import Rotation
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from 接口几何 import read,sha,Model
ref=root/'验证/压力/导向实体'
def pilot_bound(S,t,R,N=16384):
    # At each constant z the oblique cylinder cuts an ellipse. Extending to
    # the full ellipse and ignoring the key slots can only enlarge overlap.
    # Along z the radial extent is convex on each of the cone and cylinder.
    # Therefore evaluate just the end sections. A linear interpolation error
    # bound for the ellipse is obtained by mapping the circular polygon sag.
    e=R[:,2];assert e[2]>.99
    a=R[:2,:2]-np.outer(e[:2]/e[2],R[2,:2])
    c=S['entry_chamfer'];r=S['Rguide']
    p=t[2]-r*np.linalg.norm(R[2,:2])
    if p>0.:return None
    z0=max(-13.843,p);z1=min(0.,t[2]+e[2]*8.10+r*np.linalg.norm(R[2,:2]))
    angles=np.arange(N)*(2*np.pi/N)
    v=r*(np.c_[np.cos(angles),np.sin(angles)]@a.T)
    delta=np.linalg.norm(a,ord=2)*r*(1.-np.cos(np.pi/N))
    best=-np.inf
    for z in (z0,z1,np.clip(-c,z0,z1)):
        w=t[:2]+e[:2]*(z-t[2])/e[2]
        extent=np.linalg.norm(v+w,axis=1).max()+delta
        best=max(best,extent-S['Rsocket']-max(z+c,0.))
    return float(best)
def check(src,model,out):
    reference=read(ref/'导向姿态.json')
    with (ref/'导向实体.csv').open(encoding='utf-8-sig')as stream:
        gauges={(r['model'],r['pose'],r['mode']):r for r in csv.DictReader(stream)}
    meta=read(src/'model_provenance.json');S=Model.from_build(meta).S
    assert meta['target']==model
    m=mj.MjModel.from_xml_path(str(src/'data/grasp.xml'));d=mj.MjData(m)
    mj.mj_kinematics(m,d);o=d.body('socket').xpos.copy();T=d.body('socket').xmat.reshape(3,3).copy()
    j=m.joint('payload').qposadr[0];rows=[]
    pose_family='TE'if model=='TE'else'C'
    for row in reference[pose_family]['rows']:
        shape=gauges[pose_family,row['pose'],row['mode']]
        t=np.array(row['t']);rot=np.array(row['R']);d.qpos[j:j+3]=o+T@t
        d.qpos[j+3:j+7]=Rotation.from_matrix(T@rot).as_quat()[[3,0,1,2]]
        mj.mj_fwdPosition(m,d)
        hits={}
        for c in d.contact:
            a,g=[m.geom(int(n)).name for n in c.geom]
            if g.startswith('wall'):a,g=g,a
            if not a.startswith('wall')or not (g=='pilot'or g.startswith('key')):continue
            if c.dist<0.:hits[g]=max(hits.get(g,0.),float(-c.dist))
        val=max(hits.values(),default=0.);bound=pilot_bound(S,t,rot)
        item=dict(model=model,pose=row['pose'],mode=row['mode'],step=row['step'],
          prior_um=row['mesh_max_overlap_mm']*1000.,current_um=val*1000.,
          pilot_um=hits.get('pilot',0.)*1000.,upper_smooth_pilot_um=None if bound is None else bound*1000.,
          volume_mm3=float(shape['step_volume_mm3']),old_hit=bool(row['mesh_max_overlap_mm']>0.),
          new_hit=val>0.,step_hit=int(shape['intersection_solids'])>0)
        rows.append(item)
        if 'guide_envelope'in meta and bound is not None and bound<0.:assert not item['pilot_um'],item
    label='envelope'if 'guide_envelope'in meta else 'inscribed'
    value=meta.get('guide_envelope',meta.get('guide_test',{}))
    level=value.get('div',value.get('ratio',1))
    r=dict(model=model,pose_family=pose_family,method=label,resolution=level,geometry=value,sha=sha(src/'data/grasp.xml'),frames=len(rows),
        old_disagreements=sum(v['old_hit']!=v['step_hit'] for v in rows),new_disagreements=sum(v['new_hit']!=v['step_hit'] for v in rows),
        false_positive=sum(v['new_hit']and not v['step_hit']for v in rows),
        false_negative=sum(not v['new_hit']and v['step_hit']for v in rows),
        exact_gauge_disagreements=sum(v['mode']!='actual' and v['new_hit']!=v['step_hit']for v in rows))
    out.mkdir(parents=True,exist_ok=True);name=out/(model+'_'+label+str(level))
    name.with_suffix('.json').write_text(json.dumps(r,indent=2)+'\n')
    with name.with_suffix('.csv').open('w',encoding='utf-8-sig') as h:
        u=csv.DictWriter(h,fieldnames=list(rows[0]),lineterminator='\n');u.writeheader();u.writerows(rows)
    print(name.name,[(x['pose'],x['mode'],round(x['prior_um'],5),round(x['current_um'],5),x['volume_mm3'],round(x['upper_smooth_pilot_um'],5))for x in rows if x['old_hit']!=x['step_hit']or x['new_hit']!=x['step_hit']],flush=True)
    return r
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('builds',type=Path,nargs='+')
    p.add_argument('--out',type=Path,default=ref/'包络');a=p.parse_args()
    for f in a.builds:check(f,read(f/'model_provenance.json')['target'],a.out)
