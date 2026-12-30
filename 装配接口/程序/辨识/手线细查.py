"""Independent negative-reserve inquiry for an L hand link.
Reconstruct the same moving link at every integration endpoint.
A positive bound only covers the named link and the discretized cable.
The L score and contact streams remain immutable.
"""
from pathlib import Path
import numpy as np,mujoco as mj,igl,json,sys,os,argparse,math
from 整程 import read,sha

def receipt(model,r,ev,link):
    inp=read(r/'input.json');meta=read(r/'manifest.json');orig=read(r/'clearance.json')
    cfg=read(r/'harness.json');h=cfg['fan_radius_mm'];radius=cfg['radius_mm']
    assert radius==3.5 and h==8.2 and cfg['nodes']==33 and link in orig['hand_trace']
    for k in ('harness.json','harness.f64','clearance.json','pickup/coordinates.npz','start/poses.npy',
        'finish/carry.npz','start/live.mjb','start/carry.npz','finish/trajectory.csv.poses','cable_hand.f64'):
        assert sha(r/k)==meta[k],k
    for k in ['data/surfaces.npz','physics/impulse.hpp']:
        assert sha(model/k)==inp['source'][k]
    m=mj.MjModel.from_binary_path(str(r/'start/live.mjb'));bid=m.body(link).id
    with np.load(model/'data/surfaces.npz')as ar:
        V=ar['finger_'+link+'_v'];faces=ar['finger_'+link+'_f'].astype('int64')
    box=(V.min(0)+V.max(0))*.5;outer=float(np.linalg.norm(V-box,axis=1).max())
    tree=igl.AABB();tree.init(V,faces)
    # The log is end-to-end and indexed by its actual timestamps. Endpoints of the
    # piecewise-linear cable in global millimetres are array fields 32 through 130.
    w=np.memmap(r/'harness.f64','<f8','r').reshape(-1,240)
    t=w[:,0].copy();x=w[:,32:131].reshape(-1,33,3)
    with np.load(r/'finish/carry.npz')as z:wire=z['wire']
    assert len(t)==orig['cover_samples']==int(wire[86])
    L=np.r_[np.full(12,12.5),np.full(20,20.)]
    end=np.cumsum(np.vstack([wire[44:47]*1000,L[:,None]*wire[96:1120].reshape(32,32)[:,[2,5,8]]]),axis=0)
    last=np.linalg.norm(end-x[-1],axis=1)
    full=np.r_[w[1:,8]*1000,max(last.max(),wire[85]*1000)]+1.e-5
    head=np.r_[w[1:,131]*1000,max(last[:3].max(),wire[90]*1000)]+1.e-5
    assert np.all(np.diff(t)>0)
    for j in range(0,len(x)-1,2048):
        data=x[j:j+2049];e=np.linalg.norm(np.diff(data,axis=0),axis=2)
        assert np.all(e.max(1)<=full[j:j+len(e)])and np.all(e[:,:3].max(1)<=head[j:j+len(e)])
        assert abs(np.linalg.norm(np.diff(data,axis=1),axis=2)-L).max()<1.e-6
    def frames():
        with np.load(r/'pickup/coordinates.npz')as src:
            for j in range(len(src.files)):yield src['stage_'+str(j)][:,:31],1920
        yield np.load(r/'start/poses.npy',mmap_mode='r'),1920
        with np.load(r/'start/carry.npz')as data:yield data['live'][None,:31],1920
        yield np.memmap(r/'finish/trajectory.csv.poses','<f8','r').reshape(-1,31),7680
    pos=np.zeros((len(w),3));rot=np.zeros((len(w),3,3))
    movement=np.zeros(len(w));counts=np.zeros(len(w),np.int32)
    d=mj.MjData(m);seen=0;prev=None
    for a,hz in frames():
        for offset in range(0,len(a),16384):
            z=a[offset:offset+16384];u=z[:,0];b=len(z)
            if prev is not None:assert abs((u[0]-prev)-1./hz)<1.e-7,(seen,prev,u[0],hz)
            if b>1:assert np.max(abs(np.diff(u)-1./hz))<1.e-7
            prev=u[-1]
            anchors=np.searchsorted(t,u+1.e-7,side='right')-1
            assert anchors[0]>=0 and anchors[-1]<len(w)
            top=np.abs(u-t[anchors])<1.e-7
            P=np.empty((b,3));Q=np.empty((b,3,3));xp=d.xpos[bid];xr=d.xmat[bid]
            for i,row in enumerate(z):
                d.qpos[:]=row[1:];mj.mj_kinematics(m,d);P[i]=xp;Q[i]=xr.reshape(3,3)
            pos[anchors[top]]=P[top];rot[anchors[top]]=Q[top]
            np.add.at(counts,anchors[top],1)
            assert np.all(counts[anchors]==1)
            W=Q-rot[anchors]
            # The difference of proper rotations has two equal nonzero
            # singular values. Its norm is its Frobenius norm / sqrt(2).
            shift=np.linalg.norm(P-pos[anchors]+W@box,axis=1)+outer*np.sqrt(np.sum(W*W,axis=(1,2))*.5)
            np.maximum.at(movement,anchors,shift)
            seen+=b
    assert np.all(counts==1) and seen==read(r/'result.json')['steps']+1
    assert prev>=t[-1]-1.e-7 and prev-t[-1]<.0048
    print(r.name,link,seen,len(t),flush=True)
    # Use each cable frame once. If the frame is far from the hand, a
    # temporal block can be excluded using an enclosing motion ball.
    tube=np.empty_like(x)
    for j in range(0,len(w),8192):
        sl=slice(j,j+8192);tube[sl]=(x[sl]-pos[sl,None])@rot[sl]
    ledger=[];queries=0;closest=math.inf;closest_pose=None
    def visit(begin,end):
        nonlocal queries,closest,closest_pose
        j=(begin+end)//2
        a=tube[j];seg=np.diff(a,axis=0);s=slice(begin,end)
        drift=np.zeros(32)
        for u in range(begin,end,4096):
            q=slice(u,min(end,u+4096))
            shift=np.linalg.norm(tube[q]-a,axis=2)
            d=np.maximum(shift[:,1:],shift[:,:-1])+movement[q,None]+full[q,None]
            d[:,:2]+=(head[q]-full[q])[:,None]
            drift=np.maximum(drift,d.max(0))
        active=np.arange(32);values=np.full(32,-np.inf)
        # At 240 Hz the selected before/after points are known. Lower
        # bound distance to the complete segment by half its sublength
        # plus the exact monotone maximum radius in each subinterval.
        def radii(v):return radius+(h-radius)*(1-v*v*(3-2*v))
        for n in ([4,16,64,256,1024]if end-begin==1 else[4,16,64]):
            u=(np.arange(n)+.5)/n
            pts=(a[active,None,:]+u[None,:,None]*seg[active,None,:]).reshape(-1,3)
            distances=np.sqrt(tree.squared_distance(V,faces,pts)[0]).reshape(-1,n)
            queries+=len(pts)
            mids=np.minimum((active[:,None]+u)/2,1.)
            high=distances-radii(mids)
            if high.min()<closest:
                k,b=np.unravel_index(high.argmin(),high.shape)
                closest=float(high[k,b]);closest_pose=(j,int(active[k]),float(u[b]))
            left=np.minimum((active[:,None]+u-.5/n)/2,1.)
            raw=(distances-radii(left)).min(1)-.5*L[active]/n-drift[active]-1.e-7
            values[active]=np.maximum(values[active],raw)
            active=np.flatnonzero(values<.15)
            if not len(active)or (end-begin>1 and values.min() < -.5):break
        if values.min()>.1 or end-begin==1:
            k=int(values.argmin());ledger.append((begin,end,j,k,float(values[k]),float(drift[k])))
        else:
            visit(begin,j);visit(j,end)
    visit(0,len(w))
    assert ledger[0][0]==0 and ledger[-1][1]==len(w) and all(a[1]==b[0]for a,b in zip(ledger,ledger[1:]))
    hit=min(ledger,key=lambda a:a[4]);index,j,u=closest_pose
    # Track actual collision solver impulses separately from the independent
    # distance bound. The same step may involve multiple simultaneous contacts.
    rec=np.fromfile(r/'cable_hand.f64','<f8').reshape(-1,40)
    jr=rec[rec[:,2]==bid]
    measure=None
    if len(jr):
        assert np.allclose(jr[:,14:17],-jr[:,17:20],atol=1.e-12,rtol=0.)
        tk,idx=np.unique(jr[:,0],return_inverse=True)
        F=np.zeros((len(tk),3));np.add.at(F,idx,jr[:,17:20])
        force=np.linalg.norm(F,axis=1)
        measure=dict(steps=len(tk),rows=len(jr),min_gap_mm=1000*jr[:,5].min(),
             net_peak_N=force.max(),peak_s=tk[force.argmax()],first_s=tk.min(),last_s=tk.max())
    note=dict(name=r.name,input=sha(r/'input.json'),run=sha(r/'manifest.json'),code=sha(Path(__file__)),model=sha(model/'model_provenance.json'),
        link=link,source_mesh=inp['source']['data/surfaces.npz'],physics_rows=seen-1,frames=len(w),hand_radius_mm=outer,
        contact_rows_all=len(rec),solver=measure,original_margin_mm=orig['cable_reserve_mm'],original_lower_mm=orig['cable_all'][link]-radius,
        lowest_bound_mm=hit[4],closest_observed_upper_mm=closest,interval_groups=len(ledger),query_points=queries,
        unresolved=sum(b-a for a,b,*q in ledger if q[2]<=0),limiting_group=dict(first=hit[0],end_not_included=hit[1],reference=hit[2],segment=hit[3],motion_mm=hit[5]),
        sampled_closest=dict(frame=index,t=t[index],segment=j,u=u),
        interpretation='Each block covers discrete integration endpoints for this link. Negative lower bounds alone cannot prove contact. Nominal logs and decisions unchanged.')
    out=ev/'手线细查';out.mkdir(parents=True,exist_ok=True);p=out/(r.name+'_'+link+'.json')
    p.write_text(json.dumps(note,allow_nan=False,ensure_ascii=False,indent=1)+'\n')
    print(r.name,link,hit[4],closest,note['unresolved'],measure,flush=True)
if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    a=argparse.ArgumentParser(description=__doc__)
    for p in ('model','r','ev'):a.add_argument(p,type=Path)
    a.add_argument('--link',default='f3Link2')
    d=a.parse_args();receipt(d.model.resolve(),d.r.resolve(),d.ev.resolve(),d.link)
