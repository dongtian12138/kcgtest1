"""Check for geometric wedging at the actual start-of-thread poses. The test
operates only on logged rigid transforms. No pose enters the L controller."""
from pathlib import Path
import os,sys,json,csv,hashlib,tempfile,argparse,importlib
import numpy as np, mujoco as mj, fcl
from scipy.spatial.transform import Rotation
from 整程 import read,sha,base
sys.path[:0]=[str(base),str(base/'程序')]
from 接口几何 import Model
from 壳体柔度.witness import objects

def axial_test(parts,r,t):
    # Forward sleeve B in socket A. Move the sleeve towards its rear along +Z.
    def hits(back=0.,all_pairs=False):
        rel=-r.T@(t+[0.,0.,back]);tf=fcl.Transform(np.ascontiguousarray(r.T),rel.copy())
        pairs=[]
        for i,a in enumerate(parts[0]):
            a.setTransform(tf)
            for j,b in enumerate(parts[1]):
                if fcl.collide(a,b,fcl.CollisionRequest(),fcl.CollisionResult())>0:
                    if not all_pairs:return True
                    pairs.append([i,j])
        return pairs if all_pairs else False
    spots=hits(0.,True)
    if not spots:return dict(pairs=[],back_mm=0.,forward_mm=0.)
    def bracket(sign):
        # Report a local sign change only. No global minimum is implied.
        last=0.
        for step in [.001,.003,.006,.01,.02,.04,.08,.12,.18,.24,.30,.36,.42,.48,.54,.60,.70,.80,.90,1.,1.1,1.2,1.27]:
            if not hits(sign*step):
                hi=step
                for _ in range(12):
                    z=(last+hi)*.5
                    if hits(sign*z):last=z
                    else:hi=z
                return hi
            last=step
        return None
    return dict(pairs=spots,back_mm=bracket(1.),forward_mm=bracket(-1.))
def trials(b,trial,out,partial=False):
    name=trial.name;f=trial/'finish';meta=read(b/'model_provenance.json')
    assert meta['source_nq']==30 and 'registered_L'in meta
    assert read(trial/'input.json')['source']['finish/socket.bin']==sha(b/'finish/socket.bin')
    if not partial:
        rec=read(trial/'manifest.json')
        for k in ['finish/m2_steps.f64','finish/trajectory.csv.poses','finish/trajectory.csv.forces','start/live.mjb']:
            assert rec[k]==sha(trial/k)
        assert read(trial.with_name(name+'-meter')/'paired.json')['current_input']==sha(trial/'input.json')
    z=Model.from_build(meta)
    sys.path.insert(0,str(z.model))
    guide=importlib.import_module(('te38999'if z.te else 'j599')+'.gauge')
    assert Path(guide.__file__).resolve().is_relative_to(z.model.resolve())
    clear=guide.Clearance()
    with tempfile.TemporaryDirectory()as tmp:
        tables={}
        for level in [.5,.25]:
            new=Path(tmp)/(str(level)+'.bin')
            q=z.thread(new,level)
            if level==.5:assert q['out_sha']==meta['thread']['out_sha']==sha(b/'finish/socket.bin')
            tables[level]=(q,objects(new))
    def rows(k,width):
        q=f/k
        return np.memmap(q,'<f8','r',shape=(q.stat().st_size//(width*8),width))
    m=mj.MjModel.from_binary_path(str(trial/'start/live.mjb'));u=mj.MjData(m)
    with np.load(trial/'start/carry.npz')as sta:mj.mj_setState(m,u,sta['live'],mj.mjtState.mjSTATE_INTEGRATION)
    poses=rows('trajectory.csv.poses',31);physical=rows('m2_steps.f64',18)
    n=0;seq=[];details=[]
    with (f/'trajectory.csv.forces').open()as stream:
        for x in csv.DictReader(stream):
            if not x.get('last_held_z'):break
            if int(x['index'])<0:continue
            first=n;n+=int(x['steps'])
            if n>min(len(poses),len(physical)):break
            if int(x['act'])!=6 or n<=first:continue
            tick=first+int(physical[first:n,9].argmax())
            peak=physical[tick,9];assert abs(peak-float(x['max_thread']))<1.e-6
            spin=float(x['spin1'])-float(x['spin0']);dz=float(x['depth1'])-float(x['depth0'])
            seq.append(dict(action=int(x['index']),from_step=first,step=tick,N=peak,spin_deg=np.degrees(spin),
               body_feed_mm=dz,net_helix_mm=spin*7.62/(2*np.pi),act_from=float(x['t0']),act_to=float(x['t1']),
               body_low_mm=float(x['min_depth']),body_high_mm=float(x['max_depth']),maximum_guide_N=float(x['max_guide']),
               minimum_pins=int(x['min_pins']),maximum_pins=int(x['max_pins'])))
    if not partial:assert n==len(poses)==len(physical),(n,len(poses),len(physical))
    if seq:
        picked=sorted({0,min(1,len(seq)-1),len(seq)-1,int(np.argmax([v['N']for v in seq]))})
    else:picked=[]
    for k in picked:
        a=seq[k];i=a['step']
        if i<1 or a['N']<=0:continue
        u.qpos[:]=poses[i-1,1:];mj.mj_kinematics(m,u)
        sock=u.body('socket');plug=u.body('instrumented_tool');nut=u.body('ring')
        Q=sock.xmat.reshape(3,3).T
        R=Q@nut.xmat.reshape(3,3);t=Q@(nut.xpos-sock.xpos)
        C=Q@plug.xmat.reshape(3,3);v=Q@(plug.xpos-sock.xpos)
        assert abs(-v[2]-physical[i,16])<1.e-8
        assert abs(poses[i,0]-poses[i-1,0]-1/7680)<1e-9
        # The sleeve mesh uses a Ry(pi) mounting transform. Its local +Z
        # faces the opposite way to the payload. Strip this constant flip
        # before taking the axial twist, then put it back on all probes.
        flip=np.diag([-1.,1.,-1.]);theta=poses[i-1,-1]
        assert np.max(abs(R-C@flip@Rotation.from_rotvec([0.,0.,theta]).as_matrix()))<1.e-8
        assert np.max(abs(t-v+C[:,2]*poses[i-1,-2]))<1.e-8
        quat=Rotation.from_matrix(R@flip).as_quat()
        yaw=2*np.arctan2(quat[2],quat[3]);phase=(-np.degrees(yaw))%120
        level=Rotation.from_rotvec([0.,0.,yaw]).as_matrix()@flip
        assert level[2,2]<-.999999999
        assert abs(Rotation.from_matrix(R.T@level).magnitude()-np.arccos(min(1.,max(-1.,C[2,2]))))<1.e-6
        offset=t.copy();offset[:2]=0.
        tilt=float(np.degrees(np.arccos(min(1.,max(-1.,C[2,2])))))
        item=dict(action=a['action'],step=i,t=float(poses[i,0]),N=a['N'],sleeve_R=R.tolist(),sleeve_origin_mm=t.tolist(),
            depth_mm=-v[2],play_mm=poses[i-1,-2],phase_deg=phase,tilt_deg=tilt,pairs=int(physical[i,13]),
            overlap_um=-physical[i,17]*1.e3,lateral_mm=np.linalg.norm(t[:2]),supplied=bool(physical[i,0]),
            pre_sha=hashlib.sha256(poses[i-1].tobytes()).hexdigest(),tests={})
        for label,r,p in [('as_run',R,t),('zero_xy',R,offset),('vertical',level,t),('coaxial',level,offset)]:
            systems=[]
            for pitch,(_,parts)in tables.items():
                result=axial_test(parts,r,p)
                systems.append(dict(grid_deg=pitch,**result))
            item['tests'][label]=systems
        # Independent continuous finite-thread sections, only for the
        # re-centred, level probe at preserved relative axial position.
        depth=-t[2]-z.half;intervals=clear.intervals(-yaw)
        inner=[(lo,hi)for lo,hi in intervals if lo<=depth<=hi]
        want=dict(back_mm=max((depth-lo for lo,hi in inner),default=0.),
                  forward_mm=max((hi-depth for lo,hi in inner),default=0.))
        diff=[]
        for test in item['tests']['coaxial']:
            diff.append({k:abs(1000*(test[k]-amount))if test[k]is not None and amount<=1.27 else None for k,amount in want.items()})
        item['analytic']=dict(sleeve_depth_mm=depth,overlap=bool(inner),intersections=inner,
            nearest=want,full_flank_clearance_mm=clear.backlash,discretization_difference_um=diff,
            opposed_height_range_mm=2*clear.radius*np.tan(np.deg2rad(tilt)))
        details.append(item)
        print(name,a['action'],round(phase,3),round(a['N'],2),[[(len(t['pairs']),round(t['back_mm']*1e3,2)if t['back_mm']!=None else None)for t in item['tests'][kind]]for kind in ('as_run','zero_xy','vertical','coaxial')],flush=True)
    note=dict(name=name,controller='L',graded=False,partial=partial,input=sha(trial/'input.json'),
              run_id=sha(trial/'manifest.json')if not partial else None,
              script=sha(Path(__file__)),gauge=sha(Path(guide.__file__)),model=sha(b/'model_provenance.json'),meshes=[q for q,v in tables.values()],
              actions=seq,points=details,settings='Static thread check only. The two grid sizes refer to independent thread tessellations. No force prediction. Each number is a tested axial displacement, not a globally minimal path.')
    out.mkdir(exist_ok=True,parents=True)
    p=out/(name+'.json');q=p.with_suffix('.tmp')
    q.write_text(json.dumps(note,ensure_ascii=False,allow_nan=False,indent=1)+'\n');q.replace(p)
if __name__=='__main__':
    if not __debug__:raise SystemExit('verify inputs with assertions enabled')
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('build','trial','out'):p.add_argument(k,type=Path)
    p.add_argument('--partial',action='store_true')
    a=p.parse_args();trials(a.build.resolve(),a.trial.resolve(),a.out.resolve(),a.partial)
