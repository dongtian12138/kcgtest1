"""Off-policy images at the two stationary ends of a verification arc.
Rebuild occlusion from a recorded arm and the last causal cable packet.
Neither CAD clocking nor reaction force is an estimator input. The same
arm camera views only the eight exterior flats of the coupling nut."""
from pathlib import Path
import os,sys,numpy as np,json,hashlib,math,time
import mujoco as mj
here=Path(__file__).resolve().parent;sys.path[:0]=[str(here.parent),str(here.parent/'并行')]
from 间隙分辨力 import model_api,read,sha
from 同起点 import table
from 腕机估角 import scan,wrap
from 核验估角 import swing
from 后环测高 import points
def review(root,v,folder,tag):
    parent=root/'定心整程';model=parent/'A/模型';record=parent/'整程'/tag
    path=root/folder/'A'/tag;out=v/'余隙/转角差';out.mkdir(exist_ok=True,parents=True)
    sys.path[:0]=[str(model/'finish'),str(model)]
    from twin import harness,rays
    from twin.route import CENTER
    from twin.estimate import fit_rim
    from twin.dynamics import frame
    from 开手复测 import restore
    import 光学接口 as api,drive
    with np.load(record/'start/carry.npz')as x:
        m,d=drive.read(record/'start','live',x);template=x['wire'].copy()
    pose=np.memmap(path/'trace.csv.poses','<f8',mode='r').reshape(-1,31)
    wire=np.memmap(path/'loom.f64','<f8',mode='r').reshape(-1,240)
    stages=table(path/'trace.csv.forces');index={int(a['index']):a for a in stages}
    with np.load(record/'pickup/depth.npz')as x:empty=[x['fixture_'+k]for k in ['z','rays','matrix']]
    O,B,_,_=fit_rim(points(empty,CENTER),True);axes=np.eye(4);axes[:3,:3]=B;axes[:3,3]=O
    result=[]
    rays.usd('nut')
    for j in [k for k in index if 0<k<480 and int(index[k]['act'])==5]:
        if j-1 not in index or int(index[j-1]['act'])!=0:continue
        first=sum(int(a['steps'])for a in stages if 0<=int(a['index'])<j)
        if first<1920 or int(index[j]['steps'])<19200:continue
        assert abs(pose[first-1,0]-float(index[j]['t0']))<1e-7
        assert abs(pose[first-1,-1]-float(index[j]['spin0']))<1e-5
        # Last part of the held 0.25s pause and the held 0.25s brake.
        # 3 frames per pause, nominally 10 Hz. This is retrospective.
        static=[first-1761,first-993,first-225,first+17280+159,first+17280+927,first+17280+1695]
        imgs=[];absolute=[];mount=[]
        for k,id0 in enumerate(static):
            ts=pose[id0,0];wf=int(np.searchsorted(wire[:,0],ts+1.e-8,side='right'))-1;assert wf>=0
            assert -1.e-7<ts-wire[wf,0]<1/240.+1e-7
            assert (-.25<ts-float(index[j]['t0'])<0. if k<3 else 2.25<ts-float(index[j]['t0'])<2.50)
            d.qpos[:]=pose[id0,1:];d.time=ts;mj.mj_kinematics(m,d)
            cable=harness.occluder(restore(wire[wf],template,frame(d,'instrumented_tool')[:3,:3],harness.nodes))
            acquire,_,profile,h=model_api(api)(d,m,record,parent/'成像核对')
            raw=acquire('wrist',cable,11000+10*j+k,0.)
            stamp=time.perf_counter();a=scan(raw,empty,CENTER,axes,profile[0],fit_rim,rays)
            a.update(frame=k,clock_s=float(ts),wire_lag_ms=float(1000*(ts-wire[wf,0])),analysis_seconds=time.perf_counter()-stamp,
                  inputs=[hashlib.sha256(g.tobytes()).hexdigest()for g in raw])
            imgs.append(a)
            def basis(b):return d.body(b).xmat.reshape(3,3)
            absolute.append(basis('socket').T@basis('ring'));mount.append(basis('socket').T@basis('frozen_hand'))
        good=all(g['why']=='measured'for g in imgs)
        a=dict(action=j,views=imgs,readable=good)
        if good:
            delta=[float(wrap(imgs[k+3]['angle']-imgs[k]['angle']))for k in range(3)]
            h=[float(-wrap(imgs[k+3]['roll']-imgs[k]['roll'],360))for k in range(3)]
            a.update(raw_angles=[x['angle']for x in imgs],delta_deg=delta,palm_deg=h,median_deg=float(np.median(delta)))
        # Independent evaluation, no estimator or controller sees these.
        a.update(truth_ring_deg=[float(swing(absolute[k],absolute[k+3]))for k in range(3)],
           truth_palm_deg=[float(swing(mount[k],mount[k+3]))for k in range(3)],peak_stop_N=float(index[j]['max_stop']))
        print(folder,j,good,a.get('raw_angles'),a.get('delta_deg'),np.round(a['truth_ring_deg'],4),a['peak_stop_N'],flush=True)
        result.append(a)
    doc=dict(tag=tag,source=sha(path/'receipt.json'),states=sha(path/'trace.csv.poses'),wire=sha(path/'loom.f64'),
       program=sha(Path(__file__)),optical=sha(here/'腕机估角.py'),renderer=sha(here/'间隙分辨力.py'),active=False,scored=False,
       rate_assumption_hz=10,synthetic_observations=True,observations=result)
    (out/(folder+'.json')).write_text(json.dumps(doc,indent=1,ensure_ascii=False,allow_nan=False)+'\n')
if __name__=='__main__':
    assert __debug__
    for k in sys.argv[3:]:review(Path(sys.argv[1]),Path(sys.argv[2]),k,'A_L09')
