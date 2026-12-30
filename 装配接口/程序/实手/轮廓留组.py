"""Shifted ray grid plus preselected lines checked in the native STEP reader.
The original part local x axis is the ray direction."""
from pathlib import Path
import numpy as np,mujoco as mj,hashlib,sys,argparse,csv,json,zipfile,subprocess as sp,tempfile
from scipy.spatial import ConvexHull
from 零件核查 import raster,read,sha
here=Path(__file__).resolve().parent
def hullset(build,V,T):
    # All three transforms and copies checked by 零件核查. Use six labelled
    # surfaces but one distinct orientation for the additional grid.
    m=mj.MjModel.from_xml_path(str(build/'data/grasp.xml'))
    ref=read(build/'data/kit.json');name='f1Link3'
    with np.load(build/'data/surfaces.npz')as src:
        pts=src['finger_'+name+'_v'];faces=src['finger_'+name+'_f']
    X=V[T].reshape(-1,3);Y=pts[faces[-len(T):]].reshape(-1,3)
    a=X.mean(0);b=Y.mean(0);U,_,H=np.linalg.svd((X-a).T@(Y-b))
    rot=U@H;shift=b-a@rot
    assert np.max(np.linalg.norm(X@rot+shift-Y,axis=1))<1.e-7 and np.linalg.det(rot)>0
    pieces=[];verts=[];faces=[]
    for k in ref['shapes']:
        if not k.startswith('f1_f3_tip_pad_'):continue
        g=m.geom(k);ix=g.dataid[0];pos=m.mesh_vertadr[ix]
        xyz=m.mesh_vert[pos:pos+m.mesh_vertnum[ix]].astype(float)
        Q=np.zeros(9);mj.mju_quat2Mat(Q,g.quat)
        local=(xyz@Q.reshape(3,3).T+g.pos-shift)@rot.T
        obj=ConvexHull(local);faces.append(obj.simplices+sum(len(x)for x in verts));verts.append(local)
    assert len(verts)==13
    return np.vstack(verts),np.vstack(faces)
def check(data,kit,models,reader,out):
    with np.load(kit/'审查/指垫原面.npz',allow_pickle=False)as g:V,T,h=g['v'],g['t'],str(g['source'])
    output={};pairs={}
    u=52.+(np.arange(121)+.314159)*.125
    v=-10.+(np.arange(503)+.732051)*20./503
    a=raster(V,T,u,v)
    directions=[(52.095,-8.225),(52.095,8.225),(53.995,-9.225)]
    # Other positions do not depend on any prior residual.
    directions.extend((y,z)for y in (52.003,52.137,53.331,56.721,58.419,61.277,64.583,66.119)
                     for z in (-9.124,-8.882,-8.209,-8.013,-5.288,-3.951,-.485,.217,.768,1.044,4.182,7.013,8.228,9.583))
    directions=list(dict.fromkeys(directions));Y,Z=np.array(directions).T
    Y,yi=np.unique(Y,return_inverse=True);Z,zi=np.unique(Z,return_inverse=True)
    REF=raster(V,T,Y,Z)[yi.ravel(),zi.ravel()]
    assert np.isfinite(REF).all()
    with tempfile.TemporaryDirectory()as tmp:
        d=Path(tmp)
        with zipfile.ZipFile(kit/'原始资料/KCG_HandKit_Ubuntu2404.zip')as z:
            k,=[f for f in z.namelist()if '/parts/p0059_'in f and f.endswith('.step')]
            f=d/'pad.step';f.write_bytes(z.read(k));assert sha(f)==h
        filename=d/'rays.json';filename.write_text(json.dumps(directions))
        sp.run([reader,str(here/'精确交点.py'),str(f),str(filename),str(d/'x.json')],check=True)
        x=np.array(read(d/'x.json'))
    assert np.isfinite(x).all()
    for build in models:
        rec=read(build/'model_provenance.json')
        desc='completed' if 'rib_intersection'in rec else 'original'
        pad=hullset(build,V,T);q=raster(*pad,u,v)
        both=np.isfinite(a)&np.isfinite(q);diff=(a[both]-q[both])*1000
        result=raster(*pad,Y,Z)[yi.ravel(),zi.ravel()]
        pairs[desc]=result;valid=np.isfinite(result);s1=(result[valid]-x[valid])*1000
        output[desc]=dict(model=sha(build/'model_provenance.json'),target=rec['target'],
             holdout_both=int(sum(both.ravel())),holdout_rays=int(a.size),one_missing=int(np.sum(np.isfinite(a)^np.isfinite(q))),
             abs_um_50_95_max=np.percentile(abs(diff),[50,95,100]).tolist(),
             cad_rays=len(directions),cad_missed=int(np.sum(~valid)),cad_abs_um_50_95_max=np.percentile(abs(s1),[50,95,100]).tolist(),
             step_mesh_abs_um_50_95_max=np.percentile(abs((REF-x)*1000),[50,95,100]).tolist())
        print(desc,output[desc],flush=True)
    out.mkdir(exist_ok=True,parents=True);rows=[]
    for i,(y,z)in enumerate(directions):
        rows.append(dict(y=y,z=z,source='diagnostic'if i<3 else'held',step=x[i],cad_tessellation=REF[i],
                        **{k:v[i] if np.isfinite(v[i])else None for k,v in pairs.items()}))
    with (out/'实体交点.csv').open('w',encoding='utf-8-sig')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
    (out/'交点核查.json').write_text(json.dumps(dict(part=h,variants=output),indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('kit',type=Path);p.add_argument('models',type=Path,nargs=2);p.add_argument('--reader',required=True)
    p.add_argument('--out',type=Path,default=here.parents[1]/'验证/平衡/传动与线束/补全轮廓')
    x=p.parse_args();check(None,x.kit,x.models,x.reader,x.out)
