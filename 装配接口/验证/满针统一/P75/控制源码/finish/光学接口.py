"""Optical sensor backend. Only its negative screen reaches the controller.
All native simulator coordinates are consumed by the synthetic camera renderer.
Camera rays, calibration and depth form the sole input to the gap estimator.
"""
from pathlib import Path
import ctypes as ct,os,json,sys,time,traceback
from itertools import product
import numpy as np,mujoco as mj
from scipy.spatial import ConvexHull
from twin import proof,rays,harness,sensor
from twin.arm import inv,G,flip,H_B,B_W
from twin.camera import shadow
from twin.design import SEED
from twin.route import CENTER
from twin.estimate import fit_rim
from twin.dynamics import frame
from 视觉止口 import assess
import base64,gzip
def geo(folder):
    content=(folder/'腕座.js').read_text().strip()
    assert content.startswith('window.J35_WRIST=') and content.endswith(';')
    obj=json.loads(content.split('=',1)[1][:-1])
    raw=gzip.decompress(base64.b64decode(obj['geom']))
    return {g['name']:np.frombuffer(raw,dtype='<f4',offset=g['offset'],count=g['triangles']*9).reshape(-1,3,3).astype(float)for g in obj['layers']},obj
def planner(empty,profile):
    from types import SimpleNamespace
    from 后环测高 import points
    from twin.estimate import fit_rim
    from twin.route import CENTER
    from twin import proof
    from twin.camera import shadow
    origin,axes,_,_=fit_rim(points(empty,CENTER),True)
    # Ray plane of the nominal terminal rear annulus, in the camera
    # calibration from before insertion. No occupied image is read.
    calib=empty[2];frame=np.linalg.inv(CENTER)@calib
    v=empty[1]@frame[:3,:3].T@axes;o=(frame[:3,3]-origin)@axes
    depth=(profile[0]-profile[1]-o[2])/v[:,:,2]
    xy=o[:2]+v[:,:,:2]*depth[:,:,None]
    radius=np.linalg.norm(xy,axis=2)
    keep=(radius>8.6)&(radius<15.28)&(depth>20.)
    tile=SimpleNamespace(dirs=empty[1][keep].reshape(-1,1,3),shape=(int(keep.sum()),1),T=calib)
    az=np.arctan2(xy[:,:,1][keep],xy[:,:,0][keep]);angles=np.linspace(-np.pi,np.pi,13)
    def sample(enc,delta):
        q=enc.copy();q[6]+=delta
        mask=shadow(tile,calib,proof.fk(q),False).reshape(-1)>depth[keep]
        n=np.histogram(az[mask],angles)[0]
        return int(np.sum(n>=4)),int(mask.sum())
    def quality(enc,delta):
        # Prefer the closest posture when both have adequate support.
        orig=sample(enc,0.);mid=sample(enc,delta)
        select=int(orig[0]<8 and mid>orig)
        other=sample(enc,2.*delta) if select else None
        if other is not None and other>mid:select=2
        return select,orig,mid,other
    return quality

def install(code,m,trial,output):
    p=Path(trial);out=Path(output);out.mkdir(exist_ok=True,parents=True)
    sdk=ct.CDLL(str(code))
    request=json.loads((p/'pickup/prefix.json').read_text())['request']
    with np.load(p/'pickup/depth.npz')as f:empty=[f['fixture_'+k].copy()for k in ('z','rays','matrix')]
    # Public geometry of the installed model, independent of individual pose.
    source=Path(__file__).resolve().parent.parent
    config=json.loads((source/'model_provenance.json').read_text())
    profile=(31. if config['target']=='TE'else 30.31,15.0114,19.335,(-20.07),True)
    params=json.loads((source/'finish/protocol.json').read_text())
    opt,=[u for u in params['inputs'].values()if u['tag']==request['condition']]
    mode=opt['tag'];signal=opt['camera'];sensor.blocks[mode]=tuple(signal);seed=request['index']
    assert request['seed']==SEED
    layers,_=geo(Path(os.environ['J35_REPLAY_DISPLAY']))
    frame_cam=H_B@B_W
    lip=np.stack([(frame_cam@np.array([24.,0.,h,1.]))[:3]for h in (-20.,-10.)])
    block=np.array(list(product([float(lip[:,0].min()),-79.5],[-6.,6.],[float(lip[:,2].min()),65.])))
    tri=np.concatenate([*layers.values(),block[ConvexHull(block).simplices]]).reshape(-1,3)
    bracket=rays.Mesh(tri,np.arange(len(tri)).reshape(-1,3))
    optics={'wrist':rays.Tile(B_W,45.),'fixed':rays.Tile(inv(CENTER)@G,43.)}
    view=object.__new__(proof.View)
    d=mj.MjData(m)
    def acquire(name,cable,number):
        T=frame(d,'instrumented_tool');N=frame(d,'ring');S=frame(d,'socket');H=frame(d,'frozen_hand')
        tile=optics[name];wrist=name=='wrist'
        optical=H@frame_cam if wrist else G
        view.q=proof.encode(d.qpos);fk=proof.fk(view.q)
        tile.T=frame(fk,'frozen_hand')@frame_cam if wrist else G
        dz=tile.dirs@optical[2,:3]
        ground=np.divide(200.-optical[2,3],dz,out=np.full_like(dz,np.inf),where=dz<-.01)
        depth=np.minimum.reduce([rays.usd('body').depth(tile,inv(T@flip)@optical),rays.usd('nut').depth(tile,inv(N)@optical),
                    shadow(tile,optical,d,wrist),cable.depth(tile,optical),bracket.depth(tile,inv(H)@optical),
                    rays.usd('socket').depth(tile,inv(S)@optical),ground])
        if wrist:
            proxy=object.__new__(rays.Frame);proxy.tile=tile
            return sensor.sensor(depth,proxy,signal,SEED,seed,number,True,mode=='rough')
        view.tile=tile
        return view.capture(depth,seed,number,mode)[:3]
    tp=ct.POINTER(ct.c_double)
    callback=ct.CFUNCTYPE(ct.c_int,tp,tp,tp,tp,ct.c_int,ct.c_double)
    from 双侧余隙 import test as contradiction
    def sample(a,pose,angle,line,which,clock):
        try:
            start=time.perf_counter()
            d.qpos[:]=np.ctypeslib.as_array(a,shape=(m.nq,))
            d.mocap_pos[:]=np.ctypeslib.as_array(pose,shape=(m.nmocap,3))
            d.mocap_quat[:]=np.ctypeslib.as_array(angle,shape=(m.nmocap,4))
            d.time=clock;mj.mj_kinematics(m,d)
            wire=np.ctypeslib.as_array(line,shape=(1280,)).copy()
            cable=harness.occluder(wire)
            imgs={k:acquire(k,cable,4800+which)for k in optics}
            acquired=time.perf_counter()
            evidence=assess(empty,imgs,CENTER,fit_rim,profile,signal)
            # Inconsistency or loss of either view can only veto. Near-zero
            # cannot by itself generate any new withdrawal permission.
            checks=list(evidence['readings'].values())
            compatible=len(checks)==2 and all(
                r['status']=='unconfirmed' and abs(r['minimum_mm'])<=r['margin_mm']
                and abs(r['center_mm'])<=r['margin_mm'] for r in checks)
            original,clear,confirmed=contradiction(evidence,signal[1])
            if original!=compatible:raise RuntimeError("unexpected optical decision")
            compatible=confirmed
            time_read=time.perf_counter()-start
            with (out/'optics.jsonl').open('a')as stream:
                stream.write(json.dumps(dict(read=which,clock=clock,mode=mode,profile=profile,evidence=evidence,compatible=compatible,prior=original,clear=clear,depth_step=signal[1],cost_s=time_read,acquisition_s=acquired-start,processing_s=time.perf_counter()-acquired),
                    ensure_ascii=False,allow_nan=False)+'\n')
            np.savez_compressed(out/('exposure_'+str(which)+'.npz'),**{name+'_'+k:item for name,img in imgs.items()
                 for k,item in zip(('z','rays','matrix'),img)})
            return 2 if clear else (1 if compatible else 0)
        except Exception:
            traceback.print_exc();return -1
    wrapped=callback(sample)
    sdk.install_depth.argtypes=[callback];sdk.install_depth.restype=None;sdk.install_depth(wrapped)
    choose=planner(empty,profile)
    selector=ct.CFUNCTYPE(ct.c_int,tp,ct.c_double,ct.c_int,ct.c_double)
    # Warm only the kinematic camera resources before the real-time path.
    proof.model()
    from twin.camera import robot_arm,digits
    robot_arm();digits()
    before=time.perf_counter()
    choose(proof.encode(proof.model().qpos0[:21]),0.)
    startup=time.perf_counter()-before
    def plan(a,delta,op,clock):
        started=time.perf_counter()
        try:
            enc=proof.encode(np.ctypeslib.as_array(a,shape=(21,)))
            selection,stay,mid,other=choose(enc,delta)
            with (out/'view_plan.jsonl').open('a')as f:
                f.write(json.dumps(dict(action=op,clock=clock,cost_s=time.perf_counter()-started,encoded=enc.tolist(),change_rad=delta,selection=selection,stay=stay,mid=mid,opposite=other,startup_s=startup))+'\n')
            return selection
        except Exception:
            traceback.print_exc();return -1
    projected=selector(plan)
    sdk.install_view.argtypes=[selector];sdk.install_view.restype=None
    sdk.install_view(projected)
    from 外环角观测 import infer,period
    from time import perf_counter
    band_type=ct.CFUNCTYPE(ct.c_double,tp,tp,tp,tp,ct.c_int,ct.c_double)
    def band(a,pose,angle,line,which,clock):
        try:
            d.qpos[:]=np.ctypeslib.as_array(a,shape=(m.nq,))
            d.mocap_pos[:]=np.ctypeslib.as_array(pose,shape=(m.nmocap,3))
            d.mocap_quat[:]=np.ctypeslib.as_array(angle,shape=(m.nmocap,4))
            d.time=clock;mj.mj_kinematics(m,d)
            material=np.ctypeslib.as_array(line,shape=(1280,)).copy()
            cable=harness.occluder(material)
            imgs={k:acquire(k,cable,6800+which)for k in optics}
            begin=perf_counter()
            measurement=infer(empty,imgs,CENTER,fit_rim,frame_cam,rays.usd("nut"),float(signal[0]))
            cost=perf_counter()-begin
            pair=measurement['views']
            ok=measurement.get("valid",False) and len(pair)==2 and all(
              "angle"in e and e["peak"]>.5 and e["contrast"]>1.5/np.sqrt(e["samples"]) and
              e["residual"]<2.*signal[0] for e in pair.values())
            ok=bool(ok and abs(period(pair["wrist"]["angle"]-pair["fixed"]["angle"]))<.5*1.84)
            with (out/"band.jsonl").open("a")as file:
                file.write(json.dumps(dict(slot=which,time=clock,measurement=measurement,valid=ok,cost_s=cost),
                    allow_nan=False,ensure_ascii=False)+"\n")
            np.savez_compressed(out/("band_"+str(which)+".npz"),**{name+"_"+k:item for name,img in imgs.items()
                 for k,item in zip(("z","rays","matrix"),img)})
            return float(measurement["phase"]) if ok else -1.
        except Exception:
            traceback.print_exc()
            with (out/"band.error").open("a")as file:file.write(str(which)+"\n")
            return -1.
    angular=band_type(band)
    sdk.install_band.argtypes=[band_type];sdk.install_band.restype=None;sdk.install_band(angular)
    return wrapped,sdk,projected,angular
