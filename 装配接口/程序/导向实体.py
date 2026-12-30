"""Compare recorded B4 guide poses to the original STEP shells.
The virtual 4.1 mm tests are hypothetical sections, not commanded motion.
"""
from pathlib import Path
import json,sys,hashlib,argparse,csv,math
import numpy as np
root=Path(__file__).resolve().parents[1];V=root/'验证/压力'
def sha(p):
    with p.open('rb')as fp:return hashlib.file_digest(fp,'sha256').hexdigest()
def read(p):return json.loads(p.read_text())
def export(dirs,output):
    from scipy.spatial.transform import Rotation
    import mujoco as mj
    evidence=read(V/'寻键对照.json');cases={}
    for k,run in dirs.items():
        ref=evidence[k];d=run/'start'
        for name in ('poses.npy','live.mjb','carry.npz'):assert ref['pose_source'][name]==sha(d/name)
        q=np.load(d/'poses.npy',mmap_mode='r');m=mj.MjModel.from_binary_path(str(d/'live.mjb'))
        state=mj.MjData(m)
        with np.load(d/'carry.npz')as data:mj.mj_setState(m,state,data['live'],mj.mjtState.mjSTATE_INTEGRATION)
        data=[];j=m.joint('payload').qposadr[0]
        for tag in ('nearest_yaw','least_overlap_state','deepest','last'):
            item=ref[tag];i=item['step']-1;state.qpos[:]=q[i,1:];mj.mj_kinematics(m,state)
            z=state.body('socket');b=state.body('instrumented_tool')
            M=z.xmat.reshape(3,3);R=M.T@b.xmat.reshape(3,3);L=M.T@(b.xpos-z.xpos)
            yaw=math.atan2(-R[0,1],R[0,0])
            assert np.allclose(L,[item['x_mm'],item['y_mm'],-item['depth_mm']],atol=1.e-8,rtol=0.)
            assert abs(math.degrees(yaw)-item['yaw_deg'])<1.e-7
            R0=Rotation.from_euler('z',yaw).as_matrix()
            for mode in ('actual','gauge','correct_xy','correct_tilt','centered'):
                u=L.copy();rot=R.copy()
                if mode!='actual':u[2]=-ref['gauge_depth_mm']
                if mode in ('correct_xy','centered'):u[:2]=0.
                if mode in ('correct_tilt','centered'):rot=R0
                state.qpos[j:j+3]=z.xpos+M@u
                state.qpos[j+3:j+7]=Rotation.from_matrix(M@rot).as_quat()[[3,0,1,2]]
                mj.mj_fwdPosition(m,state)
                hit={}
                for c in state.contact:
                    a,g=[m.geom(int(n)).name for n in c.geom]
                    if g.startswith('wall'):a,g=g,a
                    if not a.startswith('wall')or not (g=='pilot'or g.startswith('key')):continue
                    if c.dist<0.:hit[g]=max(hit.get(g,0.),float(-c.dist))
                if mode in ('gauge','actual','centered'):
                    seed=item[dict(gauge='gauge_overlap_mm',actual='actual_overlap_mm',centered='centered_gauge_overlap_mm')[mode]]
                    assert max(abs(hit.get(label,0.)-seed.get(label,0.))for label in set(hit)|set(seed)|{'pilot'})<1.1e-6
                data.append(dict(pose=tag,mode=mode,step=i+1,angle_deg=math.degrees(yaw),tilt_deg=math.degrees(math.acos(min(1.,rot[2,2]))),
                    t=u.tolist(),R=rot.tolist(),mesh_max_overlap_mm=max(hit.values(),default=0.),mesh_contacts=hit))
        cases[k]=dict(rows=data,source=ref['pose_source'],result=ref['status'])
    output.mkdir(exist_ok=True,parents=True)
    (output/'导向姿态.json').write_text(json.dumps(cases,indent=2,allow_nan=False)+'\n')
def gauge(output):
    import cadquery as cq
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Common
    from OCP.TopTools import TopTools_ListOfShape
    from OCP.gp import gp_Trsf
    def common(a,b):
        op=BRepAlgoAPI_Common();op.SetRunParallel(False);op.SetFuzzyValue(1.e-7)
        args=TopTools_ListOfShape();args.Append(a.wrapped);op.SetArguments(args)
        tool=TopTools_ListOfShape();tool.Append(b.wrapped);op.SetTools(tool)
        op.Build()
        if not op.IsDone():raise RuntimeError('CAD boolean did not complete')
        solids=cq.Shape.cast(op.Shape()).Solids();v=sum(x.Volume(1.e-6)for x in solids)
        return v,len(solids),all(x.isValid() for x in solids)
    rows=[];rec={}
    for k,array in read(output/'导向姿态.json').items():
        cad=root.parent/('TE-D38999-J35-M3'if k=='TE'else'J599-S3')/'模型/CAD/components'
        p,s=[cad/name for name in ['P26_housing.step','S20_housing.step']]
        rec[k]=dict(plug=sha(p),socket=sha(s))
        plug=cq.importers.importStep(str(p)).val();socket=cq.importers.importStep(str(s)).val()
        assert plug.isValid()and socket.isValid()
        for row in array['rows']:
            a=gp_Trsf();a.SetValues(*np.c_[row['R'],row['t']].ravel().tolist())
            v,count,valid=common(socket,plug.moved(cq.Location(a)))
            val=dict(model=k,pose=row['pose'],mode=row['mode'],step=row['step'],yaw_deg=row['angle_deg'],tilt_deg=row['tilt_deg'],
                offset_mm=math.hypot(*row['t'][:2]),depth_mm=-row['t'][2],mesh_um=row['mesh_max_overlap_mm']*1000.,
                step_volume_mm3=v,intersection_solids=count,valid=valid)
            rows.append(val)
            print(k,row['pose'],row['mode'],round(val['mesh_um'],3),round(v,10),valid,flush=True)
    with (output/'导向实体.csv').open('w',encoding='utf-8-sig')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
    rec['source']=sha(output/'导向姿态.json')
    (output/'导向几何来源.json').write_text(json.dumps(rec,indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--extract',nargs=2,type=Path,metavar=('C','TE'))
    p.add_argument('--out',type=Path,default=V/'导向实体');z=p.parse_args()
    if z.extract:export(dict(zip(('C','TE'),z.extract)),z.out)
    else:gauge(z.out)
