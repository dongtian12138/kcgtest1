"""Shadow-only optical test. Reconstruct the terminal scene with the original
global camera and the actual released cable, plus the wrist mount. L never
took these late frames. Save measurements without changing the controller.
A translated assembly is a static synthetic gauge, not a second motion."""
import argparse,json,numpy as np,csv,os,sys,hashlib,math
from pathlib import Path
import mujoco as mj
from scipy.spatial import ConvexHull
from itertools import product
from 整程 import read,sha
from 后环测高 import measure
here=Path(__file__).resolve().parent
def hasharray(a):
    return hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()
def run(L,model,r,viewer,out,replicas):
    sys.path[:0]=[str(model),str(here/'回放')]
    from twin import proof,rays,harness,sensor,estimate
    from twin.arm import G,flip,inv,H_B,B_W
    from twin.camera import shadow
    from twin.route import CENTER
    from twin.dynamics import frame
    from 安装核对 import geo
    from twin.design import SEED
    ev=read(r/'manifest.json');setup=read(r/'input.json')
    for p in ['input.json','start/live.mjb','finish/carry.npz','pickup/depth.npz','pickup/prefix.json']:
        assert ev[p]==sha(r/p)
    for f in ['data/surfaces.npz','twin/rays.py','twin/harness.py','twin/proof.py','twin/sensor.py','twin/estimate.py','data/wiring.json','twin/inhand.py']:
        assert setup['source'][f]==sha(model/f)
    req=read(r/'pickup/prefix.json')['request']
    row=read(r.with_name(r.name+'-meter')/'registration.json')
    assert row['model']==sha(model/'model_provenance.json')and req['seed']==SEED
    params=read(L/'条件/协议.json')['inputs'][row['quality']]
    noise=req['condition'];assert noise==params['tag'];sensor.blocks[noise]=tuple(params['camera'])
    length=31. if row['variant']=='TE'else 30.31
    assert str(length)in (model/'twin/inhand.py').read_text()
    m=mj.MjModel.from_binary_path(str(r/'start/live.mjb'));d=mj.MjData(m)
    with np.load(r/'finish/carry.npz',allow_pickle=False)as a:
        mj.mj_setState(m,d,a['live'],mj.mjtState.mjSTATE_INTEGRATION)
        wire=a['wire'].copy()
    assert wire[40]==32.
    mj.mj_kinematics(m,d)
    with np.load(r/'pickup/depth.npz',allow_pickle=False)as x:
        empty=[x['fixture_'+k].copy()for k in ['z','rays','matrix']]
    # The acquisition remains centered on the fixed nominal station.
    sw=object.__new__(proof.View);sw.q=proof.encode(d.qpos)
    sw.tile=tile=rays.Tile(inv(CENTER)@G,30.);tile.T=G
    assert tile.shape==empty[0].shape and len(sw.q)==15
    socket=frame(d,'socket');plug=frame(d,'instrumented_tool');nut=frame(d,'ring')
    obstacle=shadow(tile,G,d,False)
    plate=(200.-G[2,3])/(tile.dirs@G[2,:3])
    layers,_=geo(viewer/'回放数据');cam=H_B@B_W
    lip=np.stack([(cam@np.array([24.,0.,h,1.]))[:3]for h in (-20.,-10.)])
    block=np.array(list(product([float(lip[:,0].min()),-79.5],[-6.,6.],[float(lip[:,2].min()),65.])))
    triangles=np.concatenate([*layers.values(),block[ConvexHull(block).simplices]]).reshape(-1,3)
    wrist=rays.Mesh(triangles,np.arange(len(triangles)).reshape(-1,3)).depth(tile,inv(frame(d,'frozen_hand'))@G)
    base=rays.usd('socket').depth(tile,inv(socket)@G)
    cover=np.minimum.reduce([obstacle,plate,base,wrist])
    assert np.allclose(proof.payload(d.qpos)[0],plug@flip)
    cable=harness.occluder(wire)
    def render(translation):
        lens=G.copy();lens[:3,3]-=translation
        body=rays.usd('body').depth(tile,inv(plug@flip)@lens)
        ring=rays.usd('nut').depth(tile,inv(nut)@lens)
        line=cable.depth(tile,lens)
        return np.minimum.reduce([body,ring,line,cover])
    def acquire(z,i):
        cloud=sw.capture(z,req['index'],i,noise)[:3]
        assert np.array_equal(cloud[1],empty[1]) and np.array_equal(cloud[2],empty[2])
        try:return measure(empty,cloud,CENTER,length,estimate.fit_rim),hasharray(cloud[0])
        except estimate.Reject as e:return dict(why=str(e),gap_estimate_mm=None),hasharray(cloud[0])
    # Actual, blinded late exposure comes first. Only a label-free depth
    # image and the camera parameters enter the estimator.
    original=render(np.zeros(3))
    actual=[];images=[]
    for j in range(replicas):
        fit,stamp=acquire(original,600+j);actual.append(fit);images.append(stamp)
    lock=hashlib.sha256(json.dumps(actual,sort_keys=True,allow_nan=False).encode()).hexdigest()
    # The following comparison has no connection to a control input.
    Q=inv(socket)@plug;axis=Q[:3,2]
    true=float(Q[2,3]+15.0114*axis[2]-19.335*np.linalg.norm(axis[:2]))
    gauge=[]
    for i,clearance in enumerate([0.,.15,.30,.45,.60,1.]):
        stream=render(socket[:3,2]*(clearance-true))
        obs=[]
        for j in range(replicas):
            a,_=acquire(stream,800+100*i+j);obs.append(a.get('gap_estimate_mm'))
        gauge.append(dict(static_gap_mm=clearance,observed_mm=obs))
    fitted=[a['gap_estimate_mm']for a in actual if a.get('gap_estimate_mm')is not None]
    residuals=[z-t['static_gap_mm']for t in gauge for z in t['observed_mm']if z is not None]
    bound=float(max(map(abs,residuals)))if residuals else None
    path=out/'终检视野';path.mkdir(exist_ok=True,parents=True)
    record=dict(name=r.name,model=row['model'],results=sha(r/'result.json'),input=sha(r/'input.json'),raw_empty=ev['pickup/depth.npz'],
        state=ev['finish/carry.npz'],camera_profile=params,nominal_rear_mm=length,controller_frames=0,shadow_draws=replicas,
        fixture_pixels=int(np.prod(tile.shape)),additional_occlusion_pixels=int((wrist<np.minimum(obstacle,plate)).sum()),
        fit_source=sha(here/'后环测高.py'),generator=sha(Path(__file__)),mount=sha(viewer/'回放数据/腕座.js'),
        readouts=actual,captured=images,output_hash_before_reference=lock,known_static_shift_test=gauge,
        references=replicas*len(gauge),valid_reference_fits=len(residuals),max_static_error_mm=bound,
        valid=int(len(fitted)),true_gap_mm=true,median_estimate_mm=float(np.median(fitted))if fitted else None,
        effects='additional offline frames at terminal pose; one common calibration per case; nominal outer profile; static shifts do not re-solve contacts',
        scored=False,confirms_force=False)
    path.joinpath(r.name+'.json').write_text(json.dumps(record,ensure_ascii=False,indent=1,allow_nan=False)+'\n')
    print(r.name,'actual fit',actual[0],'truth',true,'max gauge error',bound,'valid',len(fitted),len(residuals),flush=True)
if __name__=='__main__':
    if not __debug__:raise SystemExit('requires checks')
    p=argparse.ArgumentParser()
    for k in ('project','model','trial','viewer','out'):p.add_argument(k,type=Path)
    p.add_argument('--replicas',type=int,default=12);a=p.parse_args()
    run(a.project.resolve(),a.model.resolve(),a.trial.resolve(),a.viewer.resolve(),a.out.resolve(),a.replicas)
