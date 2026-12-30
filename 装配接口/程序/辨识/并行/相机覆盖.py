"""Render the already executed diagnostic grips, not a second motion.
Coverage uses labels for audit *only*. Estimation may read grey/depth arrays,
calibration and packets, never the reference transform or visibility masks.
"""
from pathlib import Path
import os,sys,json,hashlib,csv
from itertools import product
import numpy as np,mujoco as mj
from scipy.spatial import ConvexHull
here=Path(__file__).resolve().parent
sys.path[:0]=[str(here.parent),str(here.parent/'回放')]
from 开手复测 import restore
from 安装核对 import geo
from 整程 import sha,read,base
from 同起点 import table
from 终检视野 import hasharray
def run(model,r,v,source,root,dirs):
    sys.path.insert(0,str(model))
    from twin import proof,rays,harness,sensor
    from twin.arm import inv,G,flip,H_B,B_W
    from twin.camera import shadow
    from twin.dynamics import frame
    from twin.route import CENTER
    from twin.design import SEED
    m=mj.MjModel.from_binary_path(str(r/'start/live.mjb'));d=mj.MjData(m)
    with np.load(r/'start/carry.npz')as initial:
        mj.mj_setState(m,d,initial['live'],mj.mjtState.mjSTATE_INTEGRATION)
        template=initial['wire'].copy()
    assert template[40]==32 and sha(r/'start/live.mjb')==read(r/'manifest.json')['start/live.mjb']
    reg=read(r.with_name(r.name+'-meter')/'registration.json')
    req=read(r/'pickup/prefix.json')['request']
    assert reg['model']==sha(model/'model_provenance.json') and SEED==req['seed']
    params=read(source/'条件/协议.json')['inputs'][reg['quality']]
    mode=req['condition'];assert mode==params['tag'];sensor.blocks[mode]=tuple(params['camera'])
    setup=read(r/'input.json')
    bound={}
    for f in ('data/surfaces.npz','twin/rays.py','twin/arm.py','twin/sensor.py','twin/camera.py','twin/harness.py'):
        assert sha(model/f)==setup['source'][f];bound[f]=sha(model/f)
    layers,_=geo(v/'回放数据')
    cam=H_B@B_W
    lip=np.stack([(cam@np.array([24.,0.,h,1.]))[:3]for h in (-20.,-10.)])
    block=np.array(list(product([float(lip[:,0].min()),-79.5],[-6.,6.],[float(lip[:,2].min()),65.])))
    tri=np.concatenate([*layers.values(),block[ConvexHull(block).simplices]]).reshape(-1,3)
    bracket=rays.Mesh(tri,np.arange(len(tri)).reshape(-1,3))
    view=object.__new__(proof.View)
    optics={'wrist':rays.Tile(B_W,45.),'fixed':rays.Tile(inv(CENTER)@G,43.)}
    optics['fixed'].T=G
    for p in dirs:
        meta=read(p.parent/'plan.json');assert not meta['scored']
        destination=root/r.name/p.name
        destination.mkdir(parents=True,exist_ok=True)
        records={int(a['index']):a for a in table(p/'trace.csv.forces')}
        data=np.memmap(p/'trace.csv.poses','<f8','r').reshape(-1,31)
        log=np.memmap(p/'loom.f64','<f8','r').reshape(-1,240)
        out=[];original=meta['at'];t=original+15
        stamps=[('original_start',original,'t0'),('original_end',original,'t1'),('uncovered',original+7,'t1'),
                ('repositioned',original+9,'t1'),('start',t,'t0'),('turn_end',t,'t1'),('released',t+5,'t1')]
        for which,(label,op,slot) in enumerate(stamps):
            if op not in records:continue
            desired=float(records[op][slot])+(.05 if slot=='t0'else -.05)
            packet=log[np.searchsorted(log[:,0],desired,side='right')-1]
            clock=packet[0]
            assert 0<=desired-clock<=1./240.+1.e-6
            ix=np.searchsorted(data[:,0],clock-1.e-8);assert abs(data[ix,0]-clock)<1.e-7
            d.qpos[:]=data[ix,1:];d.time=clock; mj.mj_kinematics(m,d)
            T=frame(d,'instrumented_tool');N=frame(d,'ring');S=frame(d,'socket');H=frame(d,'frozen_hand')
            line=restore(packet,template,T[:3,:3],harness.nodes)
            view.q=proof.encode(d.qpos)
            fk=proof.fk(view.q)
            for name,tile in optics.items():
                wrist=name=='wrist'
                optical=H@cam if wrist else G
                tile.T=frame(fk,'frozen_hand')@cam if wrist else G
                dz=tile.dirs@optical[2,:3]
                ground=np.divide(200.-optical[2,3],dz,out=np.full_like(dz,np.inf),where=dz<-.01)
                planes=dict(body=rays.usd('body').depth(tile,inv(T@flip)@optical),sleeve=rays.usd('nut').depth(tile,inv(N)@optical),
                     hand=shadow(tile,optical,d,wrist),cable=harness.occluder(line).depth(tile,optical),
                     bracket=bracket.depth(tile,inv(H)@optical),fixture=rays.usd('socket').depth(tile,inv(S)@optical),base=ground)
                depth=np.minimum.reduce(list(planes.values()))
                if wrist:
                    f=object.__new__(rays.Frame);f.tile=tile
                    z,D,calib=sensor.sensor(depth,f,sensor.blocks[mode],SEED,req['index'],which+100,True,mode=='rough')
                else:
                    view.tile=tile
                    z,D,calib,_=view.capture(depth,req['index'],3900+which,mode)
                with (destination/(label+'_'+name+'.npz')).open('wb')as fp:
                    np.savez_compressed(fp,depth=z,rays=D,calibration=calib,nominal=CENTER,utc_sim=clock)
                # Labels for the independent visibility report only.
                selected=np.isfinite(z);counts={}
                for k,obj in [('body',T@flip),('sleeve',N),('fixture',S)]:
                    valid=(depth==planes[k])&selected
                    xf=inv(obj)@optical;xyz=(tile.dirs[valid]@xf[:3,:3].T)*depth[valid,None]+xf[:3,3]
                    rho=np.hypot(xyz[:,0],xyz[:,1])
                    if k=='body':profile=(rho>8.6)&(rho<15.28)&(xyz[:,2]<-28.)
                    if k=='sleeve':profile=(rho>21.8)&(xyz[:,2]<-5.5)&(xyz[:,2]>-21.5)
                    if k=='fixture':profile=(rho>23.75)&(abs(xyz[:,2]+19.98)<.2)
                    ids=np.histogram(np.arctan2(xyz[profile,1],xyz[profile,0]),np.linspace(-np.pi,np.pi,13))[0]
                    counts[k]=dict(all=int(valid.sum()),working=int(profile.sum()),sectors=int(sum(ids>=4)))
                out.append(dict(stage=label,index=op,camera=name,time=clock,depth_hash=hasharray(z),counts=counts))
                print(p.name,label,name,[str(y['working'])+'/'+str(y['sectors'])for y in counts.values()],flush=True)
        report=dict(case=r.name,branch=p.name,coverage_only=True,registered=False,mode=mode,source=bound,
                    code=sha(Path(__file__)),physical=sha(p/'trace.csv.poses'),wire=sha(p/'loom.f64'),shots=out)
        (destination/'visibility.json').write_text(json.dumps(report,indent=1,ensure_ascii=False)+'\n')
if __name__=='__main__':
    assert __debug__
    v=[Path(p).resolve()for p in sys.argv[1:]]
    run(*v[:5],v[5:])
