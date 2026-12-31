"""Independent FCL pair intersections at stored *pre-step* transforms.
Hold depth, clocking, axial play and ring angle fixed. Translational and
angular variants are static geometry probes, never controller signals."""
from pathlib import Path
from scipy.spatial.transform import Rotation
import sys,os,shutil,math,json,hashlib,subprocess as sp,tempfile,csv
import numpy as np,mujoco as mj
from 比对实参 import read,write,sha,report,root
from 指令与驱动 import raw,table
sys.path.insert(0,str(root/'程序/壳体柔度'))
from witness import objects,shifted_pair
def forms(m,d,state):
    d.qpos[:]=state[1:];mj.mj_kinematics(m,d)
    s=d.body('socket');g=d.body('ring');b=d.body('instrumented_tool')
    X=s.xmat.reshape(3,3);R=X.T@b.xmat.reshape(3,3);P=X.T@(b.xpos-s.xpos)
    C=g.xmat.reshape(3,3).T;real=np.r_[(C@X).T.ravel(),C@(s.xpos-g.xpos)]
    theta=math.atan2(R[1,0],R[0,0]);play,spin=d.qpos[28:30]
    alt=[]
    for label,center,level in [('recorded',False,False),('center_only',True,False),('upright_only',False,True),('both',True,True)]:
        Q=Rotation.from_euler('z',theta).as_matrix()if level else R
        pos=P.copy()
        if center:pos[:2]=0.
        ring=Q@np.diag([-1.,1.,-1.])@Rotation.from_euler('z',spin).as_matrix()
        t=np.r_[ring.ravel(),-ring.T@(pos-Q[:,2]*play)]
        if not center and not level:
            assert np.max(abs(t-real))<2.e-10,np.max(abs(t-real))
            t=real
        alt.append((label,t))
    return dict(position=P.tolist(),body_depth_mm=-P[2],offset_mm=math.hypot(*P[:2]),
          tilt_deg=float(np.rad2deg(np.arccos(R[2,2]))),azimuth_rad=theta,play_mm=play,spin_rad=spin),alt
def solver(m,trans):
    sdk=Path(shutil.which('nvcc')).resolve().parents[1]/'lib64'
    source=root/'程序/壳体柔度/witness.cpp'
    with tempfile.TemporaryDirectory()as tmp:
        exe=Path(tmp)/'reader'
        sp.run(['g++','-O3','-std=c++17','-ffp-contract=off','-I'+str(m/'finish'),source,m/'finish/overlap.o','-L'+str(sdk),'-Wl,-rpath,'+str(sdk),'-lcudart','-o',exe],check=True)
        result=sp.check_output([exe,m/'finish/socket.bin','0.080'],input=np.asarray(trans,dtype='<f8').tobytes())
    rows=[np.fromstring(i,sep=' ')for i in result.decode().splitlines()];assert len(rows)==len(trans)
    return rows
def run(U,v,tag):
    e=U/v/'新策略/联试整程';base=e/'A/模型';t=e/'整程'/tag;f=t/'finish';meter=t.with_name(tag+'-meter')
    rows=table(f/'trajectory.csv.forces');a=raw(f/'trajectory.csv.poses',31);y=raw(meter/'2.f64',22);z=raw(f/'m2_steps.f64',18);w=raw(meter/'pressure.f64',12)
    period={};k=0
    for step in rows:
        j=int(step['index']);n=int(step['steps'])
        if j<0:continue
        period[j]=(k,k+n);k+=n
    n=period[123][1];assert n<min(len(x)for x in (a,y,z,w))
    data=[];seq=[]
    rate=7680
    m=mj.MjModel.from_binary_path(str(t/'start/live.mjb'));d=mj.MjData(m)
    with np.load(t/'start/carry.npz')as archive:mj.mj_setState(m,d,archive['live'],mj.mjtState.mjSTATE_INTEGRATION)
    assert m.nq==30
    low,high=period[88];peak=z[low:high,9].max();rise=low+int(np.flatnonzero(z[low:high,9]>=peak/2)[0])
    top=low+int(z[low:high,9].argmax())
    snap=[('before',period[87][1]-1),('rising',rise),('peak',top),('unloaded_92',sum(period[92])//2),('unloaded_123',sum(period[123])//2)]
    for name,i in snap:
        info,candidates=forms(m,d,a[i-1])
        assert abs(info['body_depth_mm']-z[i,16])<1.e-7
        assert abs(a[i,0]-w[i,0])<1.e-7 and abs(y[i,0]-w[i,0])<1.e-7
        info.update(frame=name,pre_step=i,time_s=a[i-1,0],thread_sum_N=z[i,9],stop_sum_N=z[i,10],normal_hand_N=z[i,11:13].tolist(),
            recorded_gap_um=z[i,17]*1000,recorded_crossings=z[i,0],recorded_candidates=z[i,4],recorded_pressure_error_N=w[i,2],probes={})
        data.append(info)
        seq.extend((info,name,x)for name,x in candidates)
    binary=base/'finish/socket.bin';assert sha(binary)==read(t/'input.json')['source']['finish/socket.bin']
    mesh=objects(binary);resolved=solver(base,[u[-1]for u in seq])
    for (info,style,pos),ans in zip(seq,resolved,strict=True):
        pp=shifted_pair(mesh,pos,0.)
        cand=ans[3:].reshape(-1,13);sites=[]
        for row in cand:
            r=row[4:7];x=row[10:];radial=float(r[:2]@x[:2]/np.linalg.norm(r[:2]))
            sites.append(dict(radial=radial,axial=float(x[2]),overlap_um=-1000*row[3],normal=x.tolist(),type=int(row[0])))
        info['probes'][style]=dict(fcl_pairs=pp,mesh_gap_um=float(ans[0]*1000)if ans[0]<1.e6 else None,crossings=int(ans[1]),support=sites,pose=pos.tolist())
    checks={}
    for idx in [87,88,92,103,118,123]:
        begin,end=period[idx];p=w[begin:end];b=z[begin:end];q=y[begin:end]
        assert np.allclose(p[:,1],b[:,9]+b[:,10],atol=1e-8,rtol=0.)
        assert np.array_equal(p[:,0],q[:,0])
        checks[idx]=dict(records=end-begin,max_pressure_error_N=float(p[:,2].max()),max_open_force_N=float(p[:,3].max()),
          max_cone_violation_N=float(p[:,5].max()),min_gap_um=float(1000*b[:,17].min()),beyond_20um=int((b[:,17]<-.020).sum()),
          thread_range_N=[float(b[:,9].min()),float(b[:,9].max())],hand_free=int((np.max(q[:,[4,10,16,9,15,21]],axis=1)==0).sum()))
    rec=dict(version=v,case=tag,script=sha(Path(__file__)),input=sha(t/'input.json'),tool=sha(root/'程序/壳体柔度/witness.cpp'),
        utility=sha(root/'程序/壳体柔度/witness.py'),surface=sha(binary),points=data,intervals=checks,steps=n,
        trajectories={name:hashlib.sha256(x[:n].view('u1')).hexdigest()for name,x in zip(['poses','fingers','thread','pressure'],[a,y,z,w])},
        static_only=True,hardware_claim=False)
    write(report/v/'独立起步'/(tag+'_起牙干涉.json'),rec)
    for p in data:
        print(p['frame'],round(p['offset_mm'],4),round(p['tilt_deg'],3),round(p['recorded_gap_um'],3),
          [(k,len(a['fcl_pairs']),round(a['mesh_gap_um'],3) if a['mesh_gap_um'] is not None else None)for k,a in p['probes'].items()],
          [(round(x['radial'],2),round(x['axial'],2))for x in p['probes']['recorded']['support']])
if __name__=='__main__':assert __debug__;run(Path(sys.argv[1]),*sys.argv[2:4])
