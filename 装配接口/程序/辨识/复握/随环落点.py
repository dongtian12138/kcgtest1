"""Check whether one may restore a loaded contact patch with a wrist
image. Frame times use a fixed 4 Hz schedule. The motion templates come
only from wrist roll and relative positions of the eight exterior flats.
Rotation from the simulator and contact forces are read independently,
after estimation, for accuracy and slip checks. No closed-loop claim."""
from pathlib import Path
import os,sys,numpy as np,json,hashlib,math,time
import mujoco as mj
here=Path(__file__).resolve().parent;sys.path[:0]=[str(here.parent),str(here.parent/'并行')]
from 间隙分辨力 import model_api,read,sha
from 同起点 import table
from 腕机估角 import scan,wrap
from 核验估角 import swing
from 后环测高 import points
def read_view(code):
    return code['why']=='measured' and code['sector_delta']<=.5
def proposal(a,b):
    if not(read_view(a) and read_view(b)):return None
    turn=-float(wrap(b['roll']-a['roll'],360))
    measured=float(wrap(b['angle']-a['angle']))
    return dict(wrist_deg=turn,sleeve_deg=measured,relative_deg=turn-measured,
       start=(a['roll']+a['angle'])%45,end=(b['roll']+b['angle'])%45,
       following=turn>1. and measured>1. and abs(turn-measured)<=1.)
def replay(z,v,which):
    d=z/'新策略';p=d/'终检版'
    cfg={'earlier':(d/'连续/C_L01/sequence',[133,148,163]),'current':(p/'静置/C/C_L01',[118,133]),
         'fixed':(p/'恒握/C/C_L01',[118])}
    folder,indices=cfg[which];model=p/'静置/C/模型';record=z/'记录/C_L01'
    sys.path[:0]=[str(model/'finish'),str(model)]
    from twin import harness,rays
    from twin.route import CENTER
    from twin.estimate import fit_rim
    from twin.dynamics import frame
    from 开手复测 import restore
    import 光学接口 as api,drive
    surfaces=sha(model/'data/surfaces.npz')
    assert surfaces==read(record/'input.json')['source']['data/surfaces.npz']
    with np.load(record/'start/carry.npz')as x:
        m,b=drive.read(record/'start','live',x);blank=x['wire'].copy()
    pose=np.memmap(folder/'trace.csv.poses','<f8',mode='r').reshape(-1,31)
    wire=np.memmap(folder/'loom.f64','<f8',mode='r').reshape(-1,240)
    guards=np.memmap(folder/'trace.csv.guard','<f8',mode='r').reshape(-1,78)
    stages=table(folder/'trace.csv.forces');index={int(a['index']):a for a in stages}
    with np.load(record/'pickup/depth.npz')as x:empty=[x['fixture_'+k]for k in ['z','rays','matrix']]
    O,B,_,_=fit_rim(points(empty,CENTER),True);axes=np.eye(4);axes[:3,:3]=B;axes[:3,3]=O
    rays.usd('nut');call=model_api(api)
    def render(n,stamp):
        ts=pose[n,0];wf=int(np.searchsorted(wire[:,0],ts+1.e-8,side='right'))-1;assert wf>=0
        assert -1.e-7<ts-wire[wf,0]<1/240.+1e-7
        b.qpos[:]=pose[n,1:];b.time=ts;mj.mj_kinematics(m,b)
        cable=harness.occluder(restore(wire[wf],blank,frame(b,'instrumented_tool')[:3,:3],harness.nodes))
        acquire,_,profile,_=call(b,m,record,d/'随环读数')
        raw=acquire('wrist',cable,stamp,0.)
        a=scan(raw,empty,CENTER,axes,profile[0],fit_rim,rays)
        a.update(clock_s=float(ts),step=n,lag_ms=float(1000*(ts-wire[wf,0])),seed_index=stamp,
            inputs=[hashlib.sha256(g.tobytes()).hexdigest()for g in raw])
        return a
    def orientation(n):
        b.qpos[:]=pose[n,1:];mj.mj_kinematics(m,b)
        def basis(k):return b.body(k).xmat.reshape(3,3)
        return tuple(basis('socket').T@basis(k) for k in ('ring','frozen_hand'))
    def start(k):return sum(int(x['steps']) for x in stages if 0<=int(x['index'])<k)
    records=[]
    for j in indices:
        t=start(j);k=start(j+1);opening=start(j+6)-3840-1
        assert abs(float(index[j]['t0'])-pose[t,0]+1/7680.)<1e-7 and int(index[j]['act'])==6
        views=[render(f,92000+j*100+i)for i,f in enumerate(range(t+255,k,1920))]
        last=render(opening,92000+j*100+99)
        packet=guards[guards[:,1]==j]
        options=[]
        for a,b0 in zip(views,views[1:]):
            x=proposal(a,b0)
            if x is None:continue
            epoch=(b0['step']-t+1)/7680.
            packets=packet[(packet[:,3]<=epoch+1.e-9)&(packet[:,3]>epoch-.1+1.e-9)]
            if not len(packets):raise ValueError('sensor alignment')
            x.update(start_index=a['step'],end_index=b0['step'],positive=float(packets[:,55:58].sum(1).mean()),
                load=float(packets[:,52:55].mean(0).min()),alarm=bool(np.any(packets[:,70])or np.any(packets[:,9])))
            x['eligible']=x['following']and not x['alarm'] and x['positive']>.55 and x['load']>0.
            options.append(x)
        chosen=max([i for i,r in enumerate(options)if r['eligible']],key=lambda i:options[i]['sleeve_deg'],default=None)
        # Diagnostics below never change the selected interval.
        for x in options:
            l,r=(orientation(x[k])for k in ('start_index','end_index'))
            x.update(actual_sleeve_deg=float(swing(l[0],r[0])),actual_hand_deg=float(swing(l[1],r[1])))
        est=proposal(views[0],last)
        record0=dict(turn=j,views=views,opened=last,intervals=options,selected=chosen,estimate=est,
                     forward_mm=float(index[j]['depth1'])-float(index[j]['depth0']))
        records.append(record0)
        print(which,j,'usable',sum(map(read_view,views)),'/',len(views),'eligible',sum(t['eligible']for t in options),
         'best',str(options[chosen])[:350]if chosen is not None else '-',flush=True)
    out=v/'随环';out.mkdir(exist_ok=True,parents=True)
    doc=dict(tag='C_L01',case=which,scored=False,simulated_camera=True,active=False,program=sha(Path(__file__)),source=sha(folder/'trace.csv.poses'),
       wire=sha(folder/'loom.f64'),guard=sha(folder/'trace.csv.guard'),renderer=sha(here/'间隙分辨力.py'),observation=sha(here/'腕机估角.py'),
       part=surfaces,motion=sha(folder/'trace.csv.forces'),asset=sha(model/'finish/光学接口.py'),records=records)
    (out/(which+'.json')).write_text(json.dumps(doc,indent=1,allow_nan=False)+'\n')
if __name__=='__main__':
    assert __debug__;replay(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve(),sys.argv[3])
