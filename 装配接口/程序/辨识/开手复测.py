"""At times defined by the active L commands, render the original fixture
camera from the recorded plant and cable state. No dynamics are advanced.
Inspect ambiguity and occlusions AFTER the blind estimate. No vote change.
"""
import json,numpy as np,sys,csv,hashlib
from pathlib import Path
import mujoco as mj
from scipy.spatial import ConvexHull
from itertools import product
from 整程 import read,sha
from 后环测高 import measure
from 终检视野 import hasharray
here=Path(__file__).resolve().parent
def restore(sample,template,R,nodes):
    w=template.copy()
    x=sample[32:131].reshape(33,3)
    local=sample[132:228].reshape(32,3);forward=np.diff(x,axis=0)
    forward/=np.linalg.norm(forward,axis=1)[:,None]
    assert np.max(abs(np.sum(local*forward,axis=1)))<1.e-7
    assert np.max(abs(np.linalg.norm(local,axis=1)-1.))<1.e-7
    w[11:20]=R.ravel();w[44:47]=.001*x[0]
    w[96:96+32*32].reshape(32,32)[:,:9]=np.stack([local,np.cross(forward,local),forward],-1).reshape(32,9)
    assert abs(nodes(w)-x).max()<1.e-7
    return w
def image_coverage(tile,cam,center,point,length,planes):
    # Render-only, uses simulator identities. The result is never provided
    # to the fit. Evaluate only after committing the blind estimate.
    Q=np.linalg.inv(point)@cam
    rays=tile.dirs@Q[:3,:3].T
    distance=(length-Q[2,3])/rays[:,:,2]
    xyz=distance[:,:,None]*rays+Q[:3,3]
    rho=np.hypot(xyz[:,:,0],xyz[:,:,1])
    candidate=(rho>8.6)&(rho<15.28)
    labels=np.argmin(np.stack(list(planes.values())),axis=0)
    return {k:int(np.sum(candidate&(labels==i)))for i,k in enumerate(planes)}
def run(L,model,r,viewer,out):
    sys.path[:0]=[str(model),str(here/'回放')]
    from twin import proof,rays,harness,sensor,estimate
    from twin.arm import G,flip,inv,H_B,B_W
    from twin.camera import shadow
    from twin.route import CENTER
    from twin.dynamics import frame
    from 安装核对 import geo
    from twin.design import SEED
    meta=read(model/'model_provenance.json');ev=read(r/'manifest.json');setup=read(r/'input.json')
    for p in ['input.json','start/carry.npz','start/live.mjb','finish/carry.npz','pickup/depth.npz','pickup/prefix.json',
              'finish/trajectory.csv.poses','finish/trajectory.csv.reserve','finish/trajectory.csv.forces','harness.f64']:
        assert ev[p]==sha(r/p),p
    for f in ['data/surfaces.npz','twin/rays.py','twin/harness.py','twin/proof.py','twin/sensor.py','twin/estimate.py','data/wiring.json','twin/inhand.py']:
        assert sha(model/f)==setup['source'][f]
    req=read(r/'pickup/prefix.json')['request'];note=read(r.with_name(r.name+'-meter')/'registration.json')
    assert note['model']==sha(model/'model_provenance.json')and SEED==req['seed']
    noise=req['condition'];params=read(L/'条件/协议.json')['inputs'][note['quality']]
    assert noise==params['tag'];sensor.blocks[noise]=tuple(params['camera'])
    length=31. if note['variant']=='TE'else 30.31
    m=mj.MjModel.from_binary_path(str(r/'start/live.mjb'));d=mj.MjData(m)
    with np.load(r/'start/carry.npz',allow_pickle=False)as store:
        mj.mj_setState(m,d,store['live'],mj.mjtState.mjSTATE_INTEGRATION)
        template=store['wire'];assert template[40]==32
    with np.load(r/'pickup/depth.npz',allow_pickle=False)as z:
        empty=[z['fixture_'+k].copy()for k in ('z','rays','matrix')]
    sw=object.__new__(proof.View);sw.tile=tile=rays.Tile(inv(CENTER)@G,30.);tile.T=G
    assert tile.shape==empty[0].shape
    plate=(200.-G[2,3])/(tile.dirs@G[2,:3])
    layers,_=geo(viewer/'回放数据');cam=H_B@B_W
    lip=np.stack([(cam@np.array([24.,0.,h,1.]))[:3]for h in (-20.,-10.)])
    block=np.array(list(product([float(lip[:,0].min()),-79.5],[-6.,6.],[float(lip[:,2].min()),65.])))
    triangles=np.concatenate([*layers.values(),block[ConvexHull(block).simplices]]).reshape(-1,3)
    bracket=rays.Mesh(triangles,np.arange(len(triangles)).reshape(-1,3))
    with (r/'finish/trajectory.csv.forces').open()as fp:actions={int(y['index']):y for y in csv.DictReader(fp)}
    with (r/'finish/trajectory.csv.reserve').open()as fp:probes=[int(y['index'])for y in csv.DictReader(fp)if y['active']=='1']
    # Same times for every active pulse. Never select by final outcome.
    times=[]
    for i in probes:
        for label,op,delay in [('brake',i,2.350),('open_1',i+3,1.575),('open_2',i+3,1.825),('open_3',i+3,2.000)]:
            if op in actions and float(actions[op]['t1'])-float(actions[op]['t0'])>delay:
                times.append((label,op,float(actions[op]['t0'])+delay))
    cable=np.memmap(r/'harness.f64','<f8','r').reshape(-1,240)
    pos=np.memmap(r/'finish/trajectory.csv.poses','<f8','r').reshape(-1,31)
    final=read(out/'终检视野'/(r.name+'.json'))
    times.append(('final',None,float(pos[-1,0])))
    paired=[]
    for index,(label,op,t)in enumerate(times):
        if label=='final':
            with np.load(r/'finish/carry.npz',allow_pickle=False)as f:
                mj.mj_setState(m,d,f['live'],mj.mjtState.mjSTATE_INTEGRATION);wire=f['wire']
            tj=t;offset=None;assert abs(t-d.time)<1.e-8
        else:
            packet=cable[np.searchsorted(cable[:,0],t+1.e-8,side='right')-1]
            tj=packet[0];assert -1.e-7<t-tj<1./240.+1.e-7
            idx=np.searchsorted(pos[:,0],tj-1.e-8)
            assert abs(pos[idx,0]-tj)<1.e-7
            d.qpos[:]=pos[idx,1:];d.time=tj
        mj.mj_kinematics(m,d)
        tool=frame(d,'instrumented_tool');nut=frame(d,'ring');seat=frame(d,'socket')
        if label!='final':
            offset=np.linalg.norm(tool[:3,3]+meta['mount_geometry']['lever_mm']*tool[:3,2]-packet[228:231])
            assert offset<1.e-6,offset
            wire=restore(packet,template,tool[:3,:3],harness.nodes)
        sw.q=proof.encode(d.qpos)
        planes=dict(body=rays.usd('body').depth(tile,inv(tool@flip)@G),sleeve=rays.usd('nut').depth(tile,inv(nut)@G),
             hand_or_robot=shadow(tile,G,d,False),cable=harness.occluder(wire).depth(tile,G),
             bracket=bracket.depth(tile,inv(frame(d,'frozen_hand'))@G),fixture=rays.usd('socket').depth(tile,inv(seat)@G),base=plate)
        z0=np.minimum.reduce(list(planes.values()))
        slot=600 if label=='final'else 3000+index
        z,dirs,calib,_=sw.capture(z0,req['index'],slot,noise)
        assert np.array_equal(dirs,empty[1])and np.array_equal(calib,empty[2])
        fingerprint=hasharray(z)
        diagnostic={}
        try:fit=measure(empty,(z,dirs,calib),CENTER,length,estimate.fit_rim,diagnostic)
        except estimate.Reject as exc:fit=dict(why=str(exc),gap_estimate_mm=None)
        if label=='final':
            assert fingerprint==final['captured'][0]and fit==final['readouts'][0]
        result=hashlib.sha256(json.dumps(fit,allow_nan=False,sort_keys=True).encode()).hexdigest()
        visible=image_coverage(tile,G,CENTER,tool,length,planes)
        T=inv(seat)@tool
        true=T[2,3]+15.0114*T[2,2]-19.335*np.linalg.norm(T[:2,2])
        paired.append(dict(stage=label,index=op,requested_s=t,camera_clock_s=tj,cable_error_mm=offset,
                   depth_hash=fingerprint,estimate=fit,fit_diagnostics=diagnostic,estimate_hash=result,
                   truth_only_afterwards_mm=true,occlusion_diagnostic_only=visible))
        print(r.name,label,round(tj,4),fit['why'],fit['gap_estimate_mm'],round(true,5),visible,flush=True)
    rec=dict(name=r.name,model=note['model'],manifest=sha(r/'manifest.json'),result=sha(r/'result.json'),active_pulses=probes,
      program=sha(Path(__file__)),fit=sha(here/'后环测高.py'),source=sha(out/'终检视野'/(r.name+'.json')),
      reads=paired,simulated_extra_camera=True,physical_replay_steps=0,scored=False,
      scope='Shadow exposures only; scene identities for post hoc occlusion counts, never given to the plane estimator. Original L captured no such frames.')
    folder=out/'许可前视野';folder.mkdir(exist_ok=True)
    (folder/(r.name+'.json')).write_text(json.dumps(rec,allow_nan=False,ensure_ascii=False,indent=1)+'\n')
if __name__=='__main__':
    if not __debug__:raise SystemExit('requires checks')
    run(*[Path(x).resolve()for x in sys.argv[1:]])
