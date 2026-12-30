"""Separate the numerical stop, mesh convergence, and genuine off-axis interference.
The last stored pose is used only for an independent geometric evaluation.
All alternate alignment tests are static counterfactuals, not new trajectories.
"""
from 物理回读 import mj,sha,read,Model,home,sys,Path,np,tempfile,sp,json
import csv,argparse,math
from scipy.spatial.transform import Rotation
sys.path[:0]=[str(home.parent/'J599-S3/模型'),str(home.parent/'J599-R2/程序')]
from j599.facets import slice_tooth
from j599.helix import pair
from 牙面检具 import Pair
def extract(run,folder):
    d=run/'finish'
    rows=np.memmap(d/'trajectory.csv.poses',mode='r',dtype='<f8').reshape(-1,25)
    m=mj.MjModel.from_binary_path(str(run/'start/live.mjb'));s=mj.MjData(m)
    with np.load(run/'start/carry.npz')as t:mj.mj_setState(m,s,t['live'],mj.mjtState.mjSTATE_INTEGRATION)
    end=read(d/'end.json')
    assert end['result']=='unresolved thread penetration'and abs(end['t']-rows[-1,0])<1.e-9
    meter=run.with_name(run.name+'-meter')
    state=np.memmap(meter/'m2_steps.f64',mode='r',dtype='<f8').reshape(-1,18)
    forces=np.memmap(meter/'2.f64',mode='r',dtype='<f8').reshape(-1,22)
    assert len(rows)==len(state)==len(forces)
    notes=[]
    for i in (-2000,-1000,-200,-30,-6,-3,-2,-1):
        s.qpos[:]=rows[i,1:];mj.mj_kinematics(m,s)
        o=s.body('socket');g=s.body('ring');b=s.body('instrumented_tool')
        to=o.xmat.reshape(3,3).T;R=to@b.xmat.reshape(3,3);v=to@(b.xpos-o.xpos)
        Q=g.xmat.reshape(3,3).T@o.xmat.reshape(3,3);u=g.xmat.reshape(3,3).T@(o.xpos-g.xpos)
        notes.append(dict(index=i,time=float(rows[i,0]),play=float(rows[i,-2]),spin=float(rows[i,-1]),
          socket_body_R=R.tolist(),socket_body_pos=v.tolist(),body_axis_offset_mm=float(np.linalg.norm(v[:2])),
          body_tilt_deg=float(np.degrees(np.arccos(R[2,2]))),ring_from_socket=np.r_[Q.T.ravel(),u].tolist(),
          prior_step=dict(gap_um=float(state[i,17]*1000),thread_sum_N=float(state[i,9]),
                finger_normals_N=forces[i,[4,10,16]].tolist())))
    rec=dict(trial=run.name,pose_sha=sha(d/'trajectory.csv.poses'),stream_sha=sha(meter/'m2_steps.f64'),
        source=sha(d/'end.json'),stop=end['result'],settings=read(run/'input.json')['scene'],positions=notes)
    (folder/'中止姿态.json').write_text(json.dumps(rec,indent=2,ensure_ascii=False)+'\n')
    return rec
def pose_array(x,lateral=True,tilt=True):
    r=np.array(x['socket_body_R']);pos=np.array(x['socket_body_pos'])
    if not tilt:r=Rotation.from_euler('z',math.atan2(r[1,0],r[0,0])).as_matrix()
    if not lateral:pos[:2]=0.
    S=r@np.diag([-1.,1.,-1.])@Rotation.from_euler('z',x['spin']).as_matrix()
    U=pos-r[:,2]*x['play']
    t=np.r_[S.ravel(),-S.T@U]
    if lateral and tilt:assert np.allclose(t,x['ring_from_socket'],rtol=0.,atol=1.e-12)
    return t
def apply(asset,dest,run=None):
    dest.mkdir(parents=True,exist_ok=True)
    snapshot=extract(run,dest)if run else read(dest/'中止姿态.json')
    last=snapshot['positions'][-1];meta=read(asset/'model_provenance.json')
    assert meta['target']=='C'and meta['metal_pairs']==128
    poses=[(f"before_{-x['index']}",np.array(x['ring_from_socket']))for x in snapshot['positions'][:-1]]
    poses.extend([('actual',pose_array(last)),('without_tilt',pose_array(last,True,False)),
                 ('without_offset',pose_array(last,False,True)),('aligned',pose_array(last,False,False))])
    # Compile against the exact detector used for the original run.
    with tempfile.TemporaryDirectory()as td:
        tmp=Path(td);output=tmp/'scan';pfile=tmp/'transforms'
        np.asarray([t for k,t in poses],'<f8').tofile(pfile)
        sp.run(['g++','-O3','-ffp-contract=off','-std=c++17','-I'+str(asset/'finish'),
            str(Path(__file__).with_suffix('.cpp')),'-o',str(output)],check=True)
        rows=[];points=[]
        for step in (1.,.5,.25,.125,.0625,.03125):
            file=tmp/'mesh';surfaces=[]
            with file.open('wb')as f:
                for i,item in enumerate(pair()):
                    v,t=slice_tooth(item,step)
                    if i:v[:,[0,2]]*=-1.;v[:,2]-=.5
                    np.array([len(v),len(t)],'<i4').tofile(f)
                    v.astype('<f8').tofile(f);t.astype('<i4').tofile(f);surfaces.append((v,t))
            if step==.5:assert sha(file)==meta['thread']['out_sha']
            raw=sp.check_output([str(output),str(file),str(pfile)],text=True).splitlines()
            assert len(raw)==len(poses)
            # FCL receives the original arrays with the corresponding rigid transforms.
            import fcl
            gauge=Pair(surfaces)
            for (key,t),line in zip(poses,raw):
                x=np.fromstring(line,sep=' ');v=x[4:].reshape(-1,14);ngap,sheet,active,added=x[:4]
                gauge.objects[0].setTransform(fcl.Transform(np.ascontiguousarray(t[:9].reshape(3,3).T),t[9:]))
                clash=bool(fcl.collide(*gauge.objects,gauge.request,fcl.CollisionResult()))
                assert clash==bool(active),(key,step,clash,active)
                rows.append(dict(step_deg=step,pose=key,overlap_um=max(0.,-ngap*1000),projected_um=1000*sheet,
                    intersecting_pairs=int(active),added=int(added),support_count=len(v),fcl=clash,over_20um=bool(ngap<-.02),
                    radial_normal_max=max(abs(v[:,5]),default=0.),axial_normal_max=max(abs(v[:,7]),default=0.)))
                if key=='actual':
                    for row in v:
                        points.append(dict(step_deg=step,feature_class=int(row[0]),overlap_um=-row[1]*1000,r_mm=row[2],z_mm=row[3],phi_deg=row[4],
                         normal_radial=row[5],normal_tangent=row[6],normal_axial=row[7],support_gap_check_mm=np.linalg.norm(row[8:11]-row[11:14])))
                    print(step,len(v),-ngap*1000,sheet*1000,flush=True)
    for name,items in [('姿态与网格',rows),('接触特征',points)]:
        with (dest/(name+'.csv')).open('w',encoding='utf-8-sig')as f:
            w=csv.DictWriter(f,fieldnames=list(items[0]),lineterminator='\n');w.writeheader();w.writerows(items)
    fold=[x for x in rows if x['pose']=='actual']
    info=dict(runs=1,poses=len(poses),samples=len(rows),independent_overlap_sign=True,
        guard_mm=.020,profile='fixed pose only',nominal_um=fold[1]['overlap_um'],finest_um=fold[-1]['overlap_um'],
        finest_two_change_um=abs(fold[-1]['overlap_um']-fold[-2]['overlap_um']),same_data_sha=snapshot['stream_sha'])
    (dest/'定姿结果.json').write_text(json.dumps(info,indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('model',type=Path)
    p.add_argument('--run',type=Path);p.add_argument('--out',type=Path,default=home/'验证/压力/起牙')
    z=p.parse_args();apply(z.model,z.out,z.run)
