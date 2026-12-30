"""Coverage of the added mounting envelope at the integration states.
Use L's own per-link displacement certificates. Never feed this analysis
to the controller. Report partial pickup/seek spans separately."""
from pathlib import Path
import os,sys,argparse,json,math
import numpy as np
from 硬件 import read,sha
from 安装核对 import save,geo,box_bound
def aabb(x):return x.min(0),x.max(0)
def radius(lo,hi):return float(np.linalg.norm(np.maximum(abs(lo),abs(hi))))
def init(m,viewer):
    from twin.arm import H_B,B_W
    from twin.data import surface,roster
    layers,meta=geo(viewer/'回放数据')
    boxes={k:aabb(v.reshape(-1,3))for k,v in layers.items()}
    P=H_B@B_W
    rim=np.stack([(P@np.array([24.,0.,h,1.]))[:3]for h in (-20.,-10.)])
    boxes['camera_support']=(np.array([rim[:,0].min(),-6.,rim[:,2].min()]),np.array([-79.5,6.,65.]))
    # The original handbase motion certificate contains the added shells.
    extent=max(radius(*k)for k in boxes.values())
    limit=float(np.linalg.norm(surface('finger_handbase_link')[0],axis=1).max())
    assert extent<limit
    links={}
    for i,v in enumerate(roster):
        if i in (7,8):continue
        X=surface(('link_'if i<8 else'finger_')+v)[0]
        lo,hi=aabb(X);links[i]=(v,(lo+hi)*.5,(hi-lo)*.5)
    # A ball around the nominal plug frame also bounds the sleeve over
    # its stated axial excursion. The L certificate has radius 48 mm.
    z=read(m/'model_provenance.json')
    model_r=math.hypot(z['registered_L']['radial_extent_mm'],z['mount_geometry']['lever_mm']+1.)
    assert model_r<48.
    return boxes,links,extent,limit,model_r

def verify(model,r,viewer,dest,tail=None):
    sys.path[:0]=[str(model),str(model/'finish')]
    from twin.clearance import transforms,environment
    from twin.harness import nodes
    from twin.data import roster
    from twin.arm import G
    m=read(r/'manifest.json');setup=read(r/'input.json')
    for k in ['twin/clearance.py','finish/spans.cpp','finish/path.py','physics/rod.hpp','data/surfaces.npz','data/arm_g.xml']:
        assert sha(model/k)==setup['source'][k],k
    for k in ['harness.f64','harness.json','pickup/parameters.json']:
        assert sha(r/k)==m[k],k
    boxes,links,outer,cap,tool=init(model,viewer)
    cfg=read(r/'pickup/parameters.json')
    env={key:(np.array(base),np.array(half))for key,base,half in environment(cfg)}
    endstate=None
    complete=(r/'path.npz').is_file()
    if complete:
        assert sha(r/'path.npz')==m['path.npz']
        with np.load(r/'path.npz')as f:
            ids=f['bound_anchor'];v=f['poses'][ids];err=f['displacement']
            steps=int(f['rows'][-1]);assert len(v)>1 and err.shape==(69,)
        assert sha(r/'finish/carry.npz')==m['finish/carry.npz']
        with np.load(r/'finish/carry.npz')as f:endstate=f['wire']
    else:
        arrays=[]
        with np.load(r/'pickup/coordinates.npz')as z:
            for i in range(len(z.files)):arrays.append(z['stage_'+str(i)][:,:31])
        if (r/'start/poses.npy').is_file():
            arrays.append(np.load(r/'start/poses.npy',mmap_mode='r'))
        if (r/'start/carry.npz').is_file():
            with np.load(r/'start/carry.npz')as z:
                arrays.append(z['live'][None,:31]);endstate=z['wire']
        late=r/'finish/trajectory.csv.poses'
        if late.is_file()and late.stat().st_size:
            assert sha(late)==m['finish/trajectory.csv.poses']
            arrays.append(np.memmap(late,'<f8','r').reshape(-1,31))
            with np.load(r/'finish/carry.npz')as stage:endstate=stage['wire']
        steps=sum(map(len,arrays))-(endstate is not None);err=np.zeros(69)
        if (r/'start/live.mjb').exists():
            import importlib.util
            spec=importlib.util.spec_from_file_location('l_motion_bounds',model/'finish/path.py')
            motion=importlib.util.module_from_spec(spec);spec.loader.exec_module(motion)
            traces=[]
            # Include both endpoints of each chunk. Never bridge a missing frame.
            for rows in arrays:
                for i in range(0,len(rows),65536):
                    chunk=rows[i:i+65536]
                    ids,delta=motion.select(r,chunk,cfg)
                    assert ids[0]==0 and ids[-1]==len(chunk)-1
                    traces.append(chunk[ids])
                    err=np.maximum(err,delta)
            v=np.vstack(traces)
        else:v=np.vstack(arrays)
    total=read(r.with_name(r.name+'-meter')/'summary.json')['measured_steps']
    assert steps==total,(steps,total,'missing integration endpoints')
    witness=None
    if tail is not None:
        assert endstate is None and not complete
        ref=dest/'取件末态'/(r.name+'.json')
        note=read(ref)
        assert note['name']==r.name and note['source']==sha(model/'model_provenance.json')
        assert note['input']==sha(r/'input.json') and note['final']==sha(tail)and note['steps']==steps
        assert note['identical']['harness.f64']==m['harness.f64']
        with np.load(tail,allow_pickle=False)as q:
            finish=float(q['time']);endstate=q['wire'];pose=q['pose']
        assert abs(finish-v[-1,0]-1./cfg['hz'])<1.e-7
        v=np.vstack((v,np.r_[finish,pose]))
        witness=sha(ref)
    assert np.all(np.diff(v[:,0])>0.)
    w=np.memmap(r/'harness.f64','<f8','r').reshape(-1,240)
    times=w[:,0].copy();x=w[:,32:131].reshape(-1,33,3)
    assert np.max(abs(np.diff(times)))<.0048 and np.all(np.diff(times)>0.)and times[0]==0.
    if endstate is not None:
        residual=max(1000.*endstate[85],np.linalg.norm(nodes(endstate)-x[-1],axis=1).max())
    else:residual=0.
    c=np.r_[np.cumsum(w[:,8]*1000.),w[:,8].sum()*1000.+residual]
    s=v[:,0];a=np.searchsorted(times,s+1.e-8,side='right')-1
    b=np.searchsorted(times,np.r_[s[1:],s[-1]]-1.e-8,side='left')
    if endstate is not None:b[-1]=len(times)
    b=np.minimum(len(times),np.maximum(b,a))
    assert a.min()>=0
    delta=c[b]-c[a]+1.e-5+err[8]
    covered=(s<=times[-1]+1.e-8)if endstate is None else np.ones(len(s),bool)
    # Columns 23/24 retain the all-physics-step maxima up to each log
    # record. The end state covers the fraction of a sample still missing.
    sampled=np.array([np.linalg.norm(w[:,i:i+3],axis=1).max()for i in (10,13)])
    cumulative=w[:,23:25]
    assert np.all(np.diff(cumulative,axis=0)>=-1.e-10)
    peak=endstate[79:81]if endstate is not None else cumulative[-1]
    assert np.all(peak+1.e-10>=cumulative[-1])and np.all(cumulative[-1]+1.e-10>=sampled)
    def window(k):
        i=int(cumulative[:,k].argmax())
        if peak[k]>cumulative[-1,k]:return [times[-1],s[-1]]
        return [times[max(0,i-1)],times[i]]
    peakinfo=dict(source=m['harness.f64'],complete=endstate is not None,
        sample_N=sampled[0],sample_Nm=sampled[1],step_N=float(peak[0]),step_Nm=float(peak[1]),
        peak_frame_N_s=window(0),peak_frame_Nm_s=window(1),last_240Hz_s=times[-1],
        missed_poses=int(np.sum(~covered)),additional_frame=witness)
    radius_rod=np.r_[8.2,8.2,np.full(30,3.5)]
    low={};loc={}
    def store(name,data,offset,who):
        if not len(data):return
        i=int(data.argmin());x0=float(data[i])
        if x0<low.get(name,float('inf')):
            low[name]=x0;loc[name]=dict(group=who,time_s=float(s[offset+i]))
    def intersect(x,e,h,lo,hi):
        return np.linalg.norm(np.maximum(0.,np.maximum(lo-(x+e),(x-e)-hi)),axis=1)-h
    for first in range(0,len(v),4096):
        sub=slice(first,first+4096);T=transforms(v[sub]);H=T[:,8];R=H[:,:3,:3];p=H[:,:3,3]
        assert np.max(abs(T[:,7,:3,3]+45.*T[:,7,:3,2]-p))<1.e-7
        assert np.max(abs(T[:,7,:3,:3]-R))<1.e-10
        def local(x):return np.einsum('nji,nj->ni',R,x-p)
        line=(x[a[sub]]-p[:,None])@R
        valid=covered[sub]
        for label,(lo,hi)in boxes.items():
            wire=(box_bound(line,lo,hi)-radius_rod).min(1)-delta[sub]
            store('harness',wire[valid],first,label)
            store('plug',intersect(local(T[:,21,:3,3]),0.,tool+err[8]+err[42],lo,hi),first,label)
            for k,(center,e)in env.items():
                if e.ndim==0:gap=intersect(local(center),0.,float(e)+err[8],lo,hi)
                else:
                    C=(hi+lo)*.5;half=(hi-lo)*.5
                    gap=intersect(p+R@C,np.abs(R)@half,err[8],center-e,center+e)
                store(k,gap,first,label)
        for j,(name,center,extent)in links.items():
            O=T[:,j,:3,:3];ctr=T[:,j,:3,3]+O@center
            P=local(ctr);Rlocal=R.transpose(0,2,1)@O
            envelope=np.abs(Rlocal)@extent
            for label,(lo,hi)in boxes.items():
                # The larger separation along either set of box axes
                # is a valid lower bound even for skew boxes.
                gap=intersect(P,envelope,err[8]+err[j],lo,hi)
                if gap.min()<.01:
                    H0=Rlocal.transpose(0,2,1);q0=(lo+hi)*.5
                    P1=np.einsum('nij,nj->ni',H0,q0-P)
                    gap=np.maximum(gap,intersect(P1,np.abs(H0)@((hi-lo)*.5),err[8]+err[j],-extent,extent))
                store(name,gap,first,label)
    record=dict(name=r.name,source=sha(r/'manifest.json'),model=sha(model/'model_provenance.json'),program=sha(Path(__file__)),
        mount=sha(viewer/'回放数据/腕座.js'),samples=len(v),last_physics_step=int(steps),
        wire=peakinfo,original_path_file=complete,body_radius_mm=outer,certified_radius_mm=cap,displacement_error_mm=err[8],
        relative_dofs=0,bounds_mm=low,locations=loc,unresolved=[k for k,value in low.items() if value<=0.],
        cable_end_s=float(s[-1]if endstate is not None else min(s[-1],times[-1])),last_pose_s=float(s[-1]),
        scope='Existing L discrete motion bound, no continuous-time or inertial claim. Intentional attachment interfaces excluded.')
    save(dest/'腕座净空'/(r.name+'.json'),record)
    print(r.name,len(v),[(k,round(x,3))for k,x in sorted(low.items(),key=lambda e:e[1])[:4]],'line',low['harness'],record['unresolved'],flush=True)
if __name__=='__main__':
    if not __debug__:raise SystemExit('checks required')
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('model','trial','viewer','dest'):p.add_argument(k,type=Path)
    p.add_argument('--tail',type=Path)
    a=p.parse_args();verify(*[x.resolve()if x else None for x in vars(a).values()])
