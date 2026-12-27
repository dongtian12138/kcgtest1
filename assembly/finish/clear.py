"""Geometric checks after release. The controller never reads these data."""
import numpy as np
import json
from pathlib import Path
from twin.clearance import transforms, cable
from branch.ready import require
from twin.data import surface,roster
from twin.arm import fcl
from functools import lru_cache
import sys
@lru_cache(None)
def model(name):
    v,f=surface(name)
    q=fcl.BVHModel();q.beginModel(len(f),len(v))
    q.addSubModel(v,f);q.endModel()
    return fcl.CollisionObject(q)
def move(name,R):
    m=model(name)
    m.setTransform(fcl.Transform(R[:3,:3],R[:3,3]))
    return m

def gap(a,b,dist=False):
    r=fcl.CollisionResult()
    if fcl.collide(a,b,fcl.CollisionRequest(num_max_contacts=1,enable_contact=True),r):
        return -1.
    if not dist:return 0.
    r=fcl.DistanceResult()
    return fcl.distance(a,b,fcl.DistanceRequest(),r)

from twin.clearance import scene_data,collisions,read

def check_shell(t,c,ts,scope=(11,13,16),resolution=0.025, error=None):
    plate=move("socket",np.asarray(c['socket']))
    out={}
    for l in scope:
        name=roster[l]
        for kind in (["finger_","link_"] if l>=8 else ["link_"]):
            q=kind+name
            v,f=surface(q)
            lo,hi=v.min(0),v.max(0)
            # Bound the displacement of every triangle by its enclosing box corners
            # evaluated in each sampled pose. Reduce work on distant or stationary links.
            pts=np.array(np.meshgrid(*zip(lo,hi))).reshape(3,-1).T
            T=t[:,l]
            socket=np.linalg.inv(np.asarray(c["socket"]))@T
            corner=pts@socket[:,:3,:3].transpose(0,2,1)+socket[:,None,:3,3]
            # All CAD triangles lie in the convex hull of their vertices.
            plate_v=surface("socket")[0]
            d=np.maximum.reduce([corner.min(1)-plate_v.max(0),plate_v.min(0)-corner.max(1),
                                 np.zeros((len(t),3))])
            b=np.linalg.norm(d,axis=1)
            if b.min()>5.:
                out[q]=dict(calls=0,lower_mm=float(b.min()),upper_mm=None,
                            t=float(ts[b.argmin()]),hits=0,times=[])
                continue
            x=pts@T[:,:3,:3].transpose(0,2,1)+T[:,None,:3,3]
            count=0;best=1.e6;where=-1;hits=[];lower=1.e6
            def reduce(a,b):
                nonlocal best,count,where,lower
                if a>=b:return
                k=(a+b)//2
                g=gap(move(q,T[k]),plate,dist=True)
                count+=1
                if g<best:best=g;where=k
                if g<0.:hits.append(k)
                elif b-a>1:
                    change=np.linalg.norm(x[a:b]-x[k],axis=2).max()
                    # When the aim is to certify separation, spend work
                    # close to the actual collision boundary. Every skipped
                    # transform still receives the conservative bound g-change.
                    limit=max(0.,best-resolution)
                    if error is not None:
                        limit=min(limit,max(float(error[l])+.2,.6*best))
                    if g-change>limit:
                        lower=min(lower,g-change)
                        return
                lower=min(lower,g)
                reduce(a,k);reduce(k+1,b)
            reduce(0,len(ts))
            out[q]=dict(calls=count,lower_mm=float(lower),upper_mm=float(best),t=float(ts[where]),hits=len(hits),
                        times=[float(ts[i]) for i in sorted(hits)])
    return out

def robot_clearance(T,stages,config):
    scene=scene_data()[0]
    prior=scene.objects['receptacle']
    try:
        # The cylinder is unsuitable near the knuckle-to-flange clearance.
        scene.objects['receptacle']=move("socket",np.asarray(config["socket"]))
        return collisions(T,stages,config)
    finally:scene.objects['receptacle']=prior

def audit(folder,previous=None):
    cfg=json.loads((folder/'pickup/parameters.json').read_text())
    with np.load(folder/'path.npz',allow_pickle=False) as y:
        v,stages,error=y['poses'],y['blocks'],y['displacement']
    if previous is not None:
        prior=shared_path(folder,previous,v,stages,error)
        if prior is not None:return prior
    return measure(v,stages,error,cfg)


def measure(v,stages,error,cfg):
    T=transforms(v)
    require(len(roster)==17 and error.shape==(53,),'连杆名')
    shell=check_shell(T,cfg,v[:,0],range(17),resolution=.075,error=error)
    for q,r in shell.items():
        nm=q.split('_',1)[-1]
        k=roster.index(nm)
        r['sample_slack_mm']=float(error[k])
        r['all_steps_lower_mm']=r['lower_mm']-float(error[k])
    print('已核指节与法兰',min(r['all_steps_lower_mm'] for r in shell.values()),flush=True)
    arm=robot_clearance(T,stages,cfg)
    print('其余机械臂干涉记录',arm,flush=True)
    wire=cable(T,cfg['lead_deg'],cfg=cfg)
    return aggregate(shell,arm,wire,error,len(v))


def aggregate(shell,arm,wire,error,count):
    slack={name:error[17+i] for i,name in enumerate(roster)}
    slack['wrist']=error[17+8]
    limits={k:dist-float(slack.get(k,error[34])) for k,dist in wire.items()}
    return dict(fixture=shell,robot=arm,cable_anchors=wire,cable_all=limits,
        cable_radius=5.0,cable_length=250.,anchors=count,
        robot_pair_events=int(arm['hits']),
        min_gap_mm=min(r['all_steps_lower_mm'] for r in shell.values()),
        cable_reserve_mm=min(limits.values())-5.)


def shared_path(folder,previous,v,stages,error):
    """Reuse a prior bound only for the exact common samples, never for a similar path.

    Lower bounds on an entire set remain lower bounds on its subset. Use the
    current displacement budget to extend them between the current anchors.
    A prior failure or an inconclusive new bound falls back to full geometry.
    """
    from branch.ready import read,sha
    if not (previous/'clearance.json').is_file():return
    before=read(previous/'input.json')
    if before['source']!=read(folder/'input.json')['source']:return
    if sha(previous/'pickup/parameters.json')!=sha(folder/'pickup/parameters.json'):return
    prior=read(previous/'clearance.json')
    if prior['robot_pair_events'] or min(prior['min_gap_mm'],prior['cable_reserve_mm'])<=0:return
    with np.load(previous/'path.npz',allow_pickle=False) as pack:
        a,b,slack=pack['poses'],pack['blocks'],pack['displacement']
    n=min(len(a),len(v))
    require(n>0 and prior['anchors']==len(a)==len(b),'复用路径长度不同')
    mismatch=np.flatnonzero((b[:n]!=stages[:n]) | np.any(a[:n]!=v[:n],axis=1))
    if not len(mismatch) and len(v)==len(a) and np.array_equal(slack,error):
        print('复核路径的全部姿态和运动界相同，复用已有净空检查')
        return prior
    if len(mismatch):n=int(mismatch[0])
    if n<2:return
    print(f'已有几何检查覆盖前 {n} 个相同位姿，重新核算分岔后的路径',flush=True)
    tail=measure(v[n-1:],stages[n-1:],error,read(folder/'pickup/parameters.json'))
    shell=tail['fixture']
    for k,row in shell.items():
        old=prior['fixture'][k]['lower_mm']
        row['lower_mm']=min(row['lower_mm'],old)
        row['all_steps_lower_mm']=row['lower_mm']-row['sample_slack_mm']
    wire={k:min(w,prior['cable_anchors'][k]) for k,w in tail['cable_anchors'].items()}
    result=aggregate(shell,tail['robot'],wire,error,len(v))
    # A lower bound almost touching zero can be an artefact of borrowing the
    # previous minimum from a different suffix. In that case recalculate.
    if min(result['min_gap_mm'],result['cable_reserve_mm'])<=0:return
    result['reuse']=dict(equal_poses=n,original=sha(previous/'clearance.json'),
        note='下界覆盖全程。距离调用次数、上界和极值时刻只对应接续段，第一帧与前段重叠。')
    return result


if __name__=='__main__':
    folder=Path(sys.argv[1]).resolve()
    x=audit(folder)
    (folder/'clearance.json').write_text(json.dumps(x,indent=2))
    print('手座间隙与线外缘余量下界',x['min_gap_mm'],x['cable_reserve_mm'])
