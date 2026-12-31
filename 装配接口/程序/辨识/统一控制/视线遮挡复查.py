"""Post-hoc attribution of the fixed view at real logged exposure times.
No changes to observations, motion or decision. A missing-body draw is
a static diagnostic; it is never fed back to the assembly program."""
from pathlib import Path
from itertools import product
from scipy.spatial import ConvexHull
import os,sys,csv,json,numpy as np,mujoco as mj
from 比对实参 import report,read,write,sha
def restore(row,template,R,nodes):
    w=template.copy()
    pts=row[32:131].reshape(33,3);local=row[132:228].reshape(32,3)
    ahead=np.diff(pts,axis=0);ahead/=np.linalg.norm(ahead,axis=1)[:,None]
    assert np.max(abs(np.sum(local*ahead,axis=1)))<1.e-7
    w[11:20]=R.ravel();w[44:47]=.001*pts[0]
    w[96:96+32*32].reshape(32,32)[:,:9]=np.stack([local,np.cross(ahead,local),ahead],-1).reshape(32,9)
    assert abs(nodes(w)-pts).max()<1.e-7
    return w
def analyze(U,v,t):
    e=U/v/'新策略/联试整程';model=e/'A/模型';p=e/'整程'/t;meter=p.with_name(t+'-meter')
    folder=report/v/'地面';earlier=folder/'双相机覆盖'/(t+'.json');d0=read(earlier)
    camera=meter/'camera';src=read(p/'manifest.json')
    assert sha(p/'manifest.json')==read(folder/'整程'/(t+'.json'))['receipt']['trial_manifest']
    for item in ('start/live.mjb','start/carry.npz','pickup/prefix.json','pickup/depth.npz','harness.f64','finish/trajectory.csv.poses'):
        assert sha(p/item)==src[item]
    sys.path[:0]=[str(model/'finish'),str(model)]
    from twin import proof,rays,harness,sensor,estimate
    from twin.arm import G,flip,inv,H_B,B_W
    from twin.camera import shadow,hand_links,robot_arm,digits,sphere
    from twin.route import CENTER
    from twin.dynamics import frame
    from twin.design import SEED
    from 光学接口 import geo
    from 双侧余隙 import test
    from 后环测高 import measure
    from 视觉止口 import scan
    req=read(p/'pickup/prefix.json')['request'];h=read(model/'finish/protocol.json')
    h,=[x['camera']for x in h['inputs'].values()if x['tag']==req['condition']]
    sensor.blocks[req['condition']]=tuple(h)
    robot=mj.MjModel.from_binary_path(str(p/'start/live.mjb'));d=mj.MjData(robot)
    with np.load(p/'start/carry.npz')as x:
        mj.mj_setState(robot,d,x['live'],mj.mjtState.mjSTATE_INTEGRATION);template=x['wire']
    with np.load(p/'pickup/depth.npz')as f:empty=[f['fixture_'+k] for k in ('z','rays','matrix')]
    view=object.__new__(proof.View);tile=view.tile=rays.Tile(inv(CENTER)@G,43.);tile.T=G
    dz=tile.dirs@G[2,:3];ground=np.divide(200.-G[2,3],dz,out=np.full_like(dz,np.inf),where=dz<-.01)
    layers,_=geo(Path(os.environ['J35_REPLAY_DISPLAY']));P=H_B@B_W
    lip=np.stack([(P@np.array([24.,0.,h,1.]))[:3]for h in (-20.,-10.)])
    box=np.array(list(product([float(lip[:,0].min()),-79.5],[-6.,6.],[float(lip[:,2].min()),65.])))
    tri=np.concatenate([*layers.values(),box[ConvexHull(box).simplices]]).reshape(-1,3)
    bracket=rays.Mesh(tri,np.arange(len(tri)).reshape(-1,3))
    pos=np.memmap(p/'finish/trajectory.csv.poses','<f8','r').reshape(-1,31)
    wire=np.memmap(p/'harness.f64','<f8','r').reshape(-1,240)
    with (p/'finish/trajectory.csv.forces').open()as fp:
        spans={int(k['index']):k for k in csv.DictReader(fp)if int(k['index'])>=0}
    def draw_now(when,step,profile,synthetic_delta=0.):
        # Keep the acquisition noise stream for both tested postures. Read
        # actual logged poses, never merge points across separate images.
        idx=int(np.searchsorted(pos[:,0],when-1.e-8));assert abs(pos[idx,0]-when)<1.e-7
        w0=wire[np.searchsorted(wire[:,0],when+1.e-8,side='right')-1]
        d.qpos[:]=pos[idx,1:];d.qpos[6]+=np.deg2rad(synthetic_delta);d.time=when;mj.mj_kinematics(robot,d)
        T=frame(d,'instrumented_tool');N=frame(d,'ring');S=frame(d,'socket');H=frame(d,'frozen_hand')
        tube=harness.occluder(restore(w0,template,T[:3,:3],harness.nodes));view.q=proof.encode(d.qpos)
        shots={};state={}
        for channel,tile0 in [('wrist',rays.Tile(B_W,45.)),('fixed',tile)]:
            wrist=channel=='wrist'
            optical=H@P if wrist else G
            tile0.T=frame(proof.fk(view.q),'frozen_hand')@P if wrist else G
            dz=tile0.dirs@optical[2,:3]
            floor=np.divide(200.-optical[2,3],dz,out=np.full_like(dz,np.inf),where=dz<-.01)
            dep=np.minimum.reduce([rays.usd('body').depth(tile0,inv(T@flip)@optical),rays.usd('nut').depth(tile0,inv(N)@optical),
                shadow(tile0,optical,d,wrist),tube.depth(tile0,optical),bracket.depth(tile0,inv(H)@optical),
                rays.usd('socket').depth(tile0,inv(S)@optical),floor])
            if wrist:
                proxy=object.__new__(rays.Frame);proxy.tile=tile0
                img=sensor.sensor(dep,proxy,h,SEED,req['index'],4800+step,True,req['condition']=='rough')
            else:img=view.capture(dep,req['index'],4800+step,req['condition'])[:3]
            shots[channel]=img;g={}
            ret=measure(empty,img,CENTER,profile[0],estimate.fit_rim,g)
            state[channel]=dict(sectors=sum(c>=4 for c in g.get('inlier_counts',[])),why=ret['why'],
                                fit=scan(empty,img,CENTER,estimate.fit_rim,profile,h))
        compat,clear,eligible=test(dict(readings={k:r['fit']for k,r in state.items()}),h[1])
        return shots,dict(optical_pair=eligible,clear=clear,report=state,angle7_deg=float(np.rad2deg(d.qpos[6])),
            cable_lag_s=when-w0[0],seconds=when,pose=idx)
    rows=[]
    for text in (camera/'optics.jsonl').read_text().splitlines():
        x=json.loads(text);step=x['read'];target=x['clock'];saved=camera/f'exposure_{step}.npz'
        prev,=[z for z in d0['checks'] if z['open']==step]
        assert sha(saved)==prev['frame']
        i=int(np.searchsorted(pos[:,0],target-1.e-8));assert abs(pos[i,0]-target)<1.e-7
        j=int(np.searchsorted(wire[:,0],target+1.e-8,side='right')-1);lag=target-wire[j,0]
        assert -1.e-7<lag<1./240.+1.e-7
        d.qpos[:]=pos[i,1:];d.time=target;mj.mj_kinematics(robot,d)
        T=frame(d,'instrumented_tool');N=frame(d,'ring');S=frame(d,'socket');H=frame(d,'frozen_hand')
        cables=harness.occluder(restore(wire[j],template,T[:3,:3],harness.nodes));view.q=proof.encode(d.qpos)
        hands=hand_links(d)
        parts={'hand.'+k:a.depth(tile,inv(hands[k])@G) for k,a in digits().items()}
        for k,a in robot_arm().items():
            fk=np.eye(4) if k=='iiwa_link_0' else frame(d,k)
            parts['arm.'+k]=a.depth(tile,inv(fk)@G)
        parts['wrist_cam']=sphere(tile,G,(H@P)[:3,3],38.)
        assert np.array_equal(np.minimum.reduce(list(parts.values())),shadow(tile,G,d,False))
        parts.update(bracket=bracket.depth(tile,inv(H)@G),cable=cables.depth(tile,G),body=rays.usd('body').depth(tile,inv(T@flip)@G),
            ring=rays.usd('nut').depth(tile,inv(N)@G),fixture=rays.usd('socket').depth(tile,inv(S)@G),ground=ground)
        # Ray intersection with the known CAD annulus for attribution only.
        R=inv(T)@G;dirs=tile.dirs@R[:3,:3].T
        a=(x['profile'][0]-R[2,3])/dirs[:,:,2];xyz=dirs*a[:,:,None]+R[:3,3];rho=np.linalg.norm(xyz[:,:,:2],axis=2)
        band=(a>0)&(rho>8.6)&(rho<15.28)
        label=np.argmin(np.stack(list(parts.values())),axis=0)
        counts={k:int(np.count_nonzero((label==i0)&band))for i0,k in enumerate(parts)}
        counts={k:v0 for k,v0 in counts.items() if v0}
        with np.load(saved)as r:old=[r['fixed_'+k] for k in ('z','rays','matrix')]
        tests={}
        masks={'original':set(),'omit_robot':{k for k in parts if k.startswith(('arm.','hand.'))or k in ('bracket','wrist_cam')},
               'omit_cable':{'cable'}}
        masks.update({'omit_'+k:{k}for k in counts if k not in ('cable','body','ring','fixture','ground')})
        for title,excluded in masks.items():
            depth=np.minimum.reduce([a0 for k,a0 in parts.items() if k not in excluded])
            img=view.capture(depth,req['index'],4800+step,req['condition'])[:3]
            assert all(np.array_equal(old[ix],img[ix],equal_nan=True) for ix in [1,2])
            diag={};status=measure(empty,img,CENTER,x['profile'][0],estimate.fit_rim,diag)
            result=scan(empty,img,CENTER,estimate.fit_rim,x['profile'],h)
            if title=='original':
                changed=int(np.count_nonzero((img[0]!=old[0])&~(np.isnan(img[0])&np.isnan(old[0]))))
            count=diag['inlier_counts']
            tests[title]=dict(sectors=sum(k>=4 for k in count),counts=count,fit=status['why'],status=result['status'])
        original=tests['original'];actual=prev['views']['fixed']
        assert (original['fit'],original['sectors'])==(actual['diagnostic'],actual['sectors'])
        sampled,pair=draw_now(target,step,x['profile'])
        with np.load(saved)as raw:
            differences={k:int(np.count_nonzero((cloud[0]!=raw[k+'_z'])&~(np.isnan(cloud[0])&np.isnan(raw[k+'_z']))))
                for k,cloud in sampled.items()}
        assert pair['optical_pair']==x['compatible'] and differences['fixed']==changed
        alternatives=[]
        for delay in [2,4]:
            after=step+delay
            if after not in spans:continue
            cmd=spans[after]
            assert cmd['act']=='0' and int(cmd['hand_contact_steps'])==0
            # Take a single synchronized frame 100 ms before the end of
            # each already executed steady interval, never choose its best.
            _,estimated=draw_now(float(cmd['t1'])-.1,step,x['profile'])
            estimated['action']=after;alternatives.append(estimated)
        # Static view predictions only. No motor commands. Keep the
        # original 32 conductors, both camera models and the same noise.
        # Evaluate the center and BOTH ends of the nominal full gripper arc.
        reqturn=read(p/'finish/request.json')
        ctr=np.rad2deg(reqturn['corridor']['parameters'][1])
        half=.5*reqturn['actions'][step-5][2]
        packets=np.memmap(p/'finish/trajectory.csv.sensing','<f8','r').reshape(-1,14)
        ix=np.flatnonzero((packets[:,1]==step)&(packets[:,0]<=i+1))
        encoder=packets[ix[-1],5]
        possible={}
        for name,angle in [('nominal_start',ctr+half),('center',ctr),('nominal_end',ctr-half)]:
            delta=float(encoder-angle)
            _,sim=draw_now(target,step,x['profile'],delta)
            possible[name]=dict(delta_deg=delta,simulated=sim)
        rows.append(dict(open=step,exposure=sha(saved),time_s=target,cable_sample_lag_s=lag,recorded_pose=i,
            nominal_targets_only=possible,static_view_assessment='Single joint rotation for optical prediction. No dynamics or clearance checks. Not a motion or an approval.',
            original_pair=pair,depth_differences=differences,later_offline_views=alternatives,
            pixel_count=int(band.size),changed_depth_samples=changed,accepted_counts_identical=original['counts']==actual['counts'],
            projected_annulus_pixels=int(band.sum()),first_visible=counts,tests=tests))
        print(step,differences,counts,{k:v0['sectors']for k,v0 in tests.items()},
            [(a['action'],a['report']['fixed']['sectors'],a['report']['wrist']['sectors'],a['optical_pair'])for a in alternatives])
        print([(k,round(x['delta_deg'],2),x['simulated']['report']['fixed']['sectors'],x['simulated']['report']['wrist']['sectors'],x['simulated']['optical_pair'])for k,x in possible.items()])
    write(folder/'固定视线'/(t+'.json'),dict(tag=t,version=v,trial=sha(p/'manifest.json'),original=sha(earlier),source=sha(Path(__file__)),
      recorded=dict(wire=src['harness.f64'],poses=src['finish/trajectory.csv.poses']),samples=rows,
      scope='Same recorded pose and noise. Camera layers removed separately for diagnosis only. Material frame sampled at 240 Hz. Neither camera nor physical run is changed.'))
if __name__=='__main__':assert __debug__;analyze(Path(sys.argv[1]).resolve(),sys.argv[2],sys.argv[3])
