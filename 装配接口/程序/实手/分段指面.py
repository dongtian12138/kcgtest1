"""At each phase and peak, query the detailed finger mesh and the detailed
plug mesh independently of the dynamic contact hulls. No interpolated poses.
All triangle pairs outside the local AABB are excluded by a distance bound.
"""
import argparse,hashlib,json,sys,csv
from pathlib import Path
import fcl,mujoco as mj,numpy as np
from 触面读回 import probe,obj,read,sha
base=Path(__file__).resolve().parents[2]
def clip(v,f,lo,hi):
    # Retain any triangle whose box could intersect the expanded box.
    # Clip by conservative AABBs; never require all three vertices inside.
    q=np.ones(len(f),bool)
    for i in range(3):
        w=v[:,i];top=w>hi[i];low=w<lo[i];a,b,c=f.T
        q&=~((top[a]&top[b]&top[c])|(low[a]&low[b]&low[c]))
    I,J=np.unique(f[q].ravel(),return_inverse=True)
    assert len(I)>0
    return v[I],J.reshape(-1,3).astype('<i4')

def bound_distance(v,f,r,h,pad=2.):
    vv,ff=clip(v,f,r.min(0)-pad,r.max(0)+pad)
    rr,hh=clip(r,h,vv.min(0)-pad,vv.max(0)+pad)
    a=obj(vv,ff);b=obj(rr,hh)
    col=fcl.collide(a,b,fcl.CollisionRequest(num_max_contacts=1),fcl.CollisionResult())
    w=0. if col else fcl.distance(a,b,fcl.DistanceRequest(),fcl.DistanceResult())
    assert 0.<=w<pad
    return dict(surface_cross=bool(col),surface_distance_mm=float(w),hand_faces=len(f),body_faces=len(h),
            bounded_hand_faces=len(ff),bounded_body_faces=len(hh)),(rr,hh)

def capture(model,trial,dest,resultant=False):
    meta=read(model/'model_provenance.json');name=trial.name;record=trial.with_name(name+'-meter')
    before=read(trial/'input.json');finish=read(trial/'result.json');log=read(record/'summary.json')
    assert sha(trial/'result.json')==log['evidence_sha']
    assert sha(model/'data/grasp.xml')==before['source']['data/grasp.xml']
    m=mj.MjModel.from_binary_path(str(trial/'start/live.mjb'))if (trial/'start/live.mjb').is_file()else mj.MjModel.from_xml_path(str(model/'data/grasp.xml'));d=mj.MjData(m);width=m.nq+1
    assert m.nq==meta['source_nq'] and m.ngeom==meta['solver']['ngeom']
    kit=m.nq==30
    if kit:assert read(trial/'harness.json')['kit_order']==[3,2,1]
    F=trial/'finish';n=width
    labels=['transfer','entry','finish']
    def at_phase(j):
        if j==0:
            with np.load(trial/'pickup/coordinates.npz',allow_pickle=False)as z:
                return np.vstack([z['stage_'+str(i)][:,:n]for i in range(len(z.files))])
        if j==1:return np.load(trial/'start/poses.npy',mmap_mode='r',allow_pickle=False)[:,:n]
        return np.memmap(F/'trajectory.csv.poses','<f8','r').reshape(-1,n)
    def select_pose(index,j,stage):
        if j<2:return stage[index]
        if index:return stage[index-1]
        with np.load(trial/'start/carry.npz')as z:return z['live'][:n]
    bodies={m.body('instrumented_tool').id:('plug','body'),m.body('ring').id:('ring','nut')}
    src=model/'data/surfaces.npz';w=sha(src)
    assert meta['diff']['data/surfaces.npz']['output']==w
    z=np.load(src,allow_pickle=False);cache={}
    def get(key):
        if key not in cache:
            val=z[key+'_v'].astype('d')
            # The archived body is stored in the inspection frame Ry(pi),
            # the captive ring and the finger vertices in their own local frames.
            if key=='body':val*=np.array([-1.,1.,-1.])
            cache[key]=(val,z[key+'_f'].astype('i'))
        return cache[key]
    rows=[]
    highest=np.max([e['detail']['resultant_N']['max'] for e in log['stages'].values()],axis=0)if resultant else log['maxima_N']
    for j,phase in enumerate(labels):
        if phase not in log['stages']:continue
        stage=log['stages'][phase];meter=record/f'{j}.f64'
        assert sha(meter)==stage['file_sha256']
        signals=np.memmap(meter,'<f8','r').reshape(-1,22)
        poses=at_phase(j)
        assert len(poses)==len(signals)==stage['steps']
        for i in range(3):
            local=signals[:,(7 if resultant else 4)+6*i];k=int(np.argmax(local));fmax=float(local[k])
            assert fmax==(stage['detail']['resultant_N']['max'][i]if resultant else stage['per_finger_normal_peaks_N'][i])
            s=select_pose(k,j,poses)
            assert abs(s[0]-signals[k,0]+signals[k,1])<2.e-6
            d.qpos[:]=s[1:];mj.mj_fwdPosition(m,d)
            tip='f'+str(i+1);detail=[];pairs={};unpaired=[]
            for c in d.contact:
                a,b=map(int,c.geom);normal=c.frame[:3].copy()
                if m.geom(b).name.startswith(tip):a,b=b,a;normal*=-1
                if not m.geom(a).name.startswith(tip)or c.dist>0:continue
                hand=int(m.geom_bodyid[a]);body=int(m.geom_bodyid[b]);label=m.body(hand).name
                if body not in bodies:
                    unpaired.append([m.geom(a).name,m.geom(b).name]);continue
                slot,mode=bodies[body];index=label+'/'+slot
                H=d.xmat[hand].reshape(3,3);B=d.xmat[body].reshape(3,3)
                hp=(c.pos-.5*c.dist*normal-d.xpos[hand])@H
                bp=(c.pos+.5*c.dist*normal-d.xpos[body])@B
                V,T=get('finger_'+label)
                if index not in pairs:
                    Y=(V@H.T+d.xpos[hand]-d.xpos[body])@B
                    result,data=bound_distance(Y,T,*get(mode));pairs[index]=(result,data)
                _,(X,A)=pairs[index]
                # Local ray test within a two-millimetre shell. A far-side
                # intersection is not interpreted as the local gap.
                hf,h=probe(hp,normal@H,V,T);bf,t=probe(bp,normal@B,X,A)
                assert hf<2. and bf<2.
                if h is None or abs(h)>2.:h=None
                if t is None or abs(t)>2.:t=None
                detail.append(dict(pair=index,contact=c.dist,hand=m.geom(a).name,object=m.geom(b).name,
                    hand_error_mm=hf,object_error_mm=bf,hand_ray_mm=h,object_ray_mm=t,
                    normal_gap_mm=None if h is None or t is None else c.dist+t-h))
            if fmax>0 and not detail:
                print(name,phase,i+1,'no object proxy pair',unpaired,flush=True)
            rows.append(dict(phase=phase,finger=i+1,kit=3-i if kit else None,tick=k,time_s=float(signals[k,0]),
                pose_sha=hashlib.sha256(np.ascontiguousarray(s).tobytes()).hexdigest(),peak_N=fmax,
                global_peak=bool(fmax==highest[i]),proxy=detail,other=unpaired,objects={a:b for a,(b,_) in pairs.items()}))
    z.close()
    assert len(rows)==3*len(log['stages']) and all(any(e['global_peak']and e['finger']==i for e in rows)for i in (1,2,3))
    rec=dict(case=name,variant=meta['target'],nq=m.nq,model=sha(model/'model_provenance.json'),
         measured=sha(record/'summary.json'),result=log['evidence_sha'],surfaces=w,score=finish['outcome'],events=rows)
    dest.mkdir(exist_ok=True,parents=True)
    (dest/(name+'.json')).write_text(json.dumps(rec,indent=2,allow_nan=False,ensure_ascii=False)+'\n')
    for phase in labels:
        a=[t for t in rows if t['phase']==phase]
        if a:print(name,phase,[(t['finger'],round(t['peak_N'],3),[(k,v['surface_cross'],round(v['surface_distance_mm'],4))for k,v in t['objects'].items()])for t in a],flush=True)
    return rec
if __name__=='__main__':
    if not __debug__:raise SystemExit('requires enabled checks')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',type=Path);p.add_argument('trial',type=Path)
    p.add_argument('--out',type=Path,default=base/'验证/平衡/精细指面')
    p.add_argument("--resultant",action="store_true")
    u=p.parse_args();capture(u.model.resolve(),u.trial.resolve(),u.out,u.resultant)
