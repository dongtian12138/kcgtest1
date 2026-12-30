"""Replay optical observations at the previously recorded L decisions.
No dynamics, re-grading or selection on the optical result. The archived
M2 positions are display-rate, so use the last available preceding frame.
The M2 geometry is used only to test false vetoes on known positives.
"""
import sys,os,time,csv,lzma,json,tempfile,hashlib
import numpy as np,mujoco as mj
from pathlib import Path
from itertools import product
from scipy.spatial import ConvexHull
from 视觉止口 import assess,sha,read,here
from 同起点 import table
sys.path.insert(0,str(here.parent/'回放'))
from 安装核对 import geo
def series(L,view,destination,tmp):
    ctrl=L/'辨识/控制器';sys.path.insert(0,str(ctrl))
    from twin import proof,rays,harness,sensor
    from twin.arm import inv,G,flip,H_B,B_W
    from twin.camera import shadow
    from twin.dynamics import frame
    from twin.route import CENTER
    from twin.design import SEED
    from twin.estimate import fit_rim
    q=read(L/'条件/协议.json')
    for v in q['inputs'].values():sensor.blocks[v['tag']]=tuple(v['camera'])
    layers,_=geo(view/'回放数据')
    cam=H_B@B_W
    lip=np.stack([(cam@np.array([24.,0.,h,1.]))[:3]for h in (-20.,-10.)])
    block=np.array(list(product([float(lip[:,0].min()),-79.5],[-6.,6.],[float(lip[:,2].min()),65.])))
    tri=np.concatenate([*layers.values(),block[ConvexHull(block).simplices]]).reshape(-1,3)
    bracket=rays.Mesh(tri,np.arange(len(tri)).reshape(-1,3))
    optics={'wrist':rays.Tile(B_W,45.),'fixed':rays.Tile(inv(CENTER)@G,43.)}
    optics['fixed'].T=G;profile=(31.0134,14.60499966,17.5,-19.685,False)
    decisions=table(L/'结果/逐次核验摘要.csv');original=[r for r in decisions if r['版本']=='L']
    assert len(original)==32 and len({r['编号']for r in original})==32
    for rec in original:
        num,env,quality,part=[rec[k] for k in ('编号','环境','精度','工况')]
        root=L/'辨识/运行'/env/quality/part
        cache=tmp/(num+'.json')
        if cache.is_file() and read(cache)['code']==sha(Path(__file__)):continue
        req=read(root/'pickup/prefix.json')['request'];setup=read(root/'input.json')
        mode=req['condition'];i=req['index'];spec=q['inputs'][quality]
        assert spec['tag']==mode and req['seed']==SEED and read(root/'复核.json')['概览']['终态']=='SEATED_AND_LOADED'
        manifest=read(root/'manifest.json');hist=table(root/'finish/trajectory.csv.qualification')
        end=next(int(k['turn'])for k in hist if int(k['current'])==1)
        fin=table(root/'finish/trajectory.csv.forces')
        ts=float(next(k['t1']for k in fin if int(k['index'])==end+5))-.05
        for k in ['start/carry.npz','finish/trajectory.csv.qualification','finish/trajectory.csv.forces']:
            assert sha(root/k)==manifest[k]
        blob=lzma.decompress((root/'start/live.mjb.xz').read_bytes())
        assert hashlib.sha256(blob).hexdigest()==manifest['start/live.mjb']
        with tempfile.TemporaryDirectory(dir=tmp)as name:
            f=Path(name)/'m.mjb';f.write_bytes(blob);m=mj.MjModel.from_binary_path(str(f))
        d=mj.MjData(m)
        with np.load(root/'start/carry.npz')as a:
            mj.mj_setState(m,d,a['live'],mj.mjtState.mjSTATE_INTEGRATION);wire=a['wire'].copy()
        with np.load(root/'姿态.npz')as a:
            j=np.searchsorted(a['seconds'],ts,side='right')-1;t=float(a['seconds'][j])
            assert 0<=ts-t<=1./24.+1.e-5
            d.qpos[:]=a['q'][:,j];d.time=t
            nodes=a['wire'][:,:,j].astype(float);director=a['frame'][:,:,j].astype(float)
        mj.mj_normalizeQuat(m,d.qpos);mj.mj_kinematics(m,d)
        T=frame(d,'instrumented_tool');N=frame(d,'ring');S=frame(d,'socket');H=frame(d,'frozen_hand')
        forward=np.diff(nodes,axis=0);forward/=np.linalg.norm(forward,axis=1)[:,None]
        director-=forward*np.sum(director*forward,axis=1)[:,None];director/=np.linalg.norm(director,axis=1)[:,None]
        wire[11:20]=T[:3,:3].ravel();wire[44:47]=.001*nodes[0]
        wire[96:96+32*32].reshape(32,32)[:,:9]=np.stack([director,np.cross(forward,director),forward],-1).reshape(32,9)
        err=float(np.max(abs(harness.nodes(wire)-nodes)))
        if err>.002:raise ValueError((num,'cable',err))
        sw=object.__new__(proof.View);sw.q=proof.encode(d.qpos)
        fk=proof.fk(sw.q)
        # The historical empty image was not archived. Render the empty
        # stationary socket under the same fixed optical calibration.
        sw.tile=optics['fixed']
        plane=(200.-G[2,3])/(sw.tile.dirs@G[2,:3])
        empty0=np.minimum(plane,rays.usd('socket').depth(sw.tile,inv(S)@G))
        empty=sw.capture(empty0,i,2201,mode)[:3]
        inputs={}
        for name,tile in optics.items():
            wrist=name=='wrist'
            optical=H@cam if wrist else G
            tile.T=frame(fk,'frozen_hand')@cam if wrist else G
            dz=tile.dirs@optical[2,:3]
            ground=np.divide(200.-optical[2,3],dz,out=np.full_like(dz,np.inf),where=dz<-.01)
            depth=np.minimum.reduce([rays.usd('body').depth(tile,inv(T@flip)@optical),rays.usd('nut').depth(tile,inv(N)@optical),
                     shadow(tile,optical,d,wrist),harness.occluder(wire).depth(tile,optical),
                     bracket.depth(tile,inv(H)@optical),rays.usd('socket').depth(tile,inv(S)@optical),ground])
            if wrist:
                box=object.__new__(rays.Frame);box.tile=tile
                inputs[name]=sensor.sensor(depth,box,sensor.blocks[mode],SEED,i,106,True,mode=='rough')
            else:
                sw.tile=tile;inputs[name]=sw.capture(depth,i,3906,mode)[:3]
        result=assess(empty,inputs,CENTER,fit_rim,profile,spec['camera'])
        h=read(root/'result.json')['hold'];assert h['hand_contact_steps']==0 and min(h['stop_normal_sum_N'])>0
        output=dict(number=num,env=env,level=quality,case=part,turn=end,requested=ts,sampled=t,cable_error_mm=err,inspection=result,
            hold_min_N=min(h['stop_normal_sum_N']),pose=sha(root/'姿态.npz'),manifest=sha(root/'manifest.json'),code=sha(Path(__file__)))
        cache.write_text(json.dumps(output,ensure_ascii=False,allow_nan=False,indent=1)+'\n')
        print(num,result['status'],[round(u['minimum_mm'],4)if 'minimum_mm'in u else 'unknown'for u in result['readings'].values()],flush=True)
    rows=[read(tmp/(r['编号']+'.json'))for r in original]
    destination.mkdir(parents=True,exist_ok=True)
    (destination/'M2正例.json').write_text(json.dumps(dict(profile=profile,controller=sha(ctrl/'finish/continuous.cpp'),scheduled=False,
        checker=sha(here/'视觉止口.py'),code=sha(Path(__file__)),counts={k:sum(x['inspection']['status']==k for x in rows)for k in ('gap','unconfirmed','unknown')},
        records=rows),indent=1,ensure_ascii=False,allow_nan=False)+'\n')
if __name__=='__main__':
    assert __debug__;series(*[Path(p).resolve()for p in sys.argv[1:5]])
