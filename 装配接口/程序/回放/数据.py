"""Export a compact view of the measured 2042_local trials, including failed runs.
The meshes shown are kinematic reference surfaces. All plotted contact peaks
come from every integrated step of the sidecar, not the rendering geometry.
"""
import sys,os,numpy as np,json,struct,hashlib,zlib,gzip,math
from scipy.spatial.transform import Rotation
from pathlib import Path
import mujoco as mj
root=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(root),str(root/'程序')]
from 接口几何 import Model,meshes,sha,read
dst=root/'构建/回放';dst.mkdir(parents=True,exist_ok=True)
R=Path(sys.argv[1]).resolve()
roster=[f'iiwa_link_{i}'for i in range(8)]+['handbase_link','f1Link1','f1Link2','f1Link3','f2Link1','f2Link2','f3Link1','f3Link2','f3Link3']
store=bytearray()
def binary(x,dtype='<f4'):
    store.extend(bytes((-len(store))%4))
    v=np.ascontiguousarray(x,dtype=dtype)
    h=[len(store),v.size]
    store.extend(v.tobytes());return h
cache={}
def savegeom(k,v,t):
    lo=v.min(0);scale=np.maximum(np.ptp(v,axis=0)/65535.,1.e-12)
    enc=np.rint((v-lo)/scale).astype('<u2')
    assert abs(enc*scale+lo-v).max()<.005
    idx='<u2'if len(v)<65536 else'<u4'
    assert t.max()<len(v)
    key=hashlib.sha256(enc.tobytes()+np.ascontiguousarray(t,dtype=idx).tobytes()).hexdigest()
    if key not in cache:
        f=np.ascontiguousarray(t,dtype=idx).ravel()
        ff=np.diff(f,prepend=f[:1]*0).astype(idx)
        assert np.array_equal(np.cumsum(ff,dtype=f.dtype),f)
        cache[key]=dict(v=binary(enc,'<u2'),f=binary(ff,idx),wide=idx=='<u4')
    return dict(name=k,lo=lo.tolist(),scale=scale.tolist(),**cache[key])
def robot():
    out=[]
    for i,k in enumerate(roster):
        f=R/'B4-C-16/replay/meshes'/(k+'.npz')
        assert sha(f)==sha(R/'B4-TE-16/replay/meshes'/f.name)
        p=np.load(f,allow_pickle=False)
        out.append(savegeom(k,p['v'].astype(float),p['t']))
    return out
def outer(code):
    z=Model(code)
    rows=read(z.model/'parts.json');allparts={p['name']:p for p in rows}
    if not z.te:
        for key in ('插针','插孔'):
            for p in read(z.model/'备选'/(key+'.json')):allparts[p['name']]=p
    out=[];used=set()
    for k,v,t in meshes(z.glb):
        if k in used:continue
        used.add(k)
        if k[4:] in ('collet','bond','sleeve','leaf','hood','keeper','blades','moving','wave','insert','seal_support','seal_support_full'):continue
        row=allparts[k]
        xyz=np.array(row['xyz'],float)
        v=v-xyz[0]
        # For room-scale motion use a lighter tessellation of the SAME
        # STEP. The sleeve itself always keeps the detailed gripping mesh.
        if k not in ('P26_coupling_ring','P26_mark','S20_blue','S20_red'):
            file=z.model/row['file']
            simple=dst/'运动网格'/(sha(file)+'.npz')
            with np.load(simple,allow_pickle=False)as y:
                vertices=y['v'];faces=y['f']
                assert np.max(abs(np.ptp(v,axis=0)-np.ptp(vertices,axis=0)))<.14,k
                v,t=vertices,faces
        group=19 if k.startswith('S20')else (18 if k in ('P26_coupling_ring','P26_mark') else 17)
        if group==18:v=(v+[0.,0.,z.half])*[-1.,1.,-1.]
        spec=savegeom(k,v,t);spec.update(group=group,instances=xyz.tolist(),color=row['color'],material=row['material'])
        out.append(spec)
    print(code,'exported',len(out),'groups',len(store),flush=True)
    assert all(k in used for k in ['S20_housing','P26_housing','P26_coupling_ring'])
    return out
def compact(P,Q):
    return np.concatenate((P,Rotation.from_matrix(Q.reshape(-1,3,3)).as_quat().reshape(*P.shape[:-1],4)),axis=-1)
def trial(k):
    code=k.split('-')[1];name=k+'-2042-local';p=R/'runs'/name
    if code in ('C','TE'):
        name=code+'_2042_local';p=R/'弹性试验'/name
    log=p.with_name(name+'-meter');r=read(p/'result.json');m=read(log/'summary.json')
    document=read(root/'验证/静摩擦/地面'/name/'证据.json')['summary']
    assert m['evidence_sha']==sha(p/'result.json')and r['outcome']==document['status']
    cfg=read(p/'pickup/parameters.json')
    motion=np.load(p/'path.npz',allow_pickle=False)
    Q=motion['poses'];last=float(Q[-1,0]);sub=int(m['stages']['finish']['Hz']);assert sub==7680
    assert abs(last-r['simulated_s'])<1.e-7 and Q.shape[1]==25
    # Uniform display spacing and every block transition. Keep a separate
    # scalar stream with the highest-amplitude integration sample per bin.
    t=Q[:,0];block=motion['blocks']
    assert (np.diff(t)>0).all(),np.min(np.diff(t))
    edge=np.flatnonzero(block[1:]!=block[:-1])+1
    ind=np.unique(np.minimum(len(t)-1,np.r_[0,len(t)-1,edge,np.searchsorted(t,np.arange(0.,last,.04))]))
    q=Q[ind,1:];t=t[ind]
    mg=mj.MjModel.from_binary_path(str(p/'start/live.mjb'));dg=mj.MjData(mg)
    with np.load(p/'start/carry.npz',allow_pickle=False)as a:mj.mj_setState(mg,dg,a['live'],mj.mjtState.mjSTATE_INTEGRATION)
    assert mg.body(19).name=='instrumented_tool' and mg.body(20).name=='ring'and mg.nq==24
    assert [mg.body(j).name for j in range(2,18)]==roster[1:8]+['frozen_hand']+roster[9:]
    ids=list(range(2,18))+[19,20]
    P=np.empty((len(t),18,3));A=np.empty((len(t),18,3,3))
    for i,s in enumerate(q):
        dg.qpos[:]=s;mj.mj_kinematics(mg,dg)
        P[i]=dg.xpos[ids];A[i]=dg.xmat[ids].reshape(18,3,3)
    O=dg.body('socket');S=O.xmat.reshape(3,3)
    expected=np.array(cfg['socket']);assert np.allclose(expected[:3,3],O.xpos)and np.allclose(expected[:3,:3],S)
    Z=Model(code);D=-((P[:,16]-O.xpos)@S)[:,2]
    assert abs(D[-1]-r['final_depth_mm'])<2.e-6
    spin=np.rad2deg(q[:,23]-np.interp(r['milestone_s'],t,q[:,23]))
    gap=Z.S['shoulder']-D
    packed=compact(P,A)
    # A frame contains 18 actual positions/orientations. Keep differences
    # of successive encoded floats bit-exact, with no quaternion sign jumps.
    flips=np.sum(packed[1:,:,3:]*packed[:-1,:,3:],axis=2)<0.
    packed[1:,:,3:]*=np.cumprod(np.where(flips,-1,1),axis=0)[:,:,None]
    payload=packed.astype('<f4').view('<u4')
    assert abs(packed[:,:,:3]-payload.view('<f4')[:,:,:3]).max()<1.e-4
    encoded=payload.copy();encoded[1:]^=payload[:-1]
    assert np.array_equal(np.bitwise_xor.accumulate(encoded,axis=0),payload)
    recorded=np.zeros((len(t),4));peak=np.zeros(3);peak_at=np.zeros(3);begin=0;check=0
    for num,stage in enumerate(['transfer','entry','finish']):
        path=log/(str(num)+'.f64')
        assert sha(path)==m['stages'][stage]['file_sha256']
        x=np.memmap(path,dtype='<f8',mode='r').reshape(-1,22)
        assert np.min(np.diff(x[:,0]))>0
        pos=np.minimum(len(t)-1,np.searchsorted(t+1.e-8,x[:,0]))
        f=x[:,4:].reshape(-1,3,6)
        y=f[:,:,0]
        for j in range(3):
            np.maximum.at(recorded[:,j],pos,y[:,j])
            ix=np.argmax(y[:,j])
            if y[ix,j]>peak[j]:peak[j]=y[ix,j];peak_at[j]=x[ix,0]
        moment=f[:,:,4].sum(1)*.001
        np.maximum.at(recorded[:,3],pos,moment)
        check+=len(x)
    assert np.allclose(recorded[:,:3].max(0),m['maxima_N'])and check==r['steps']
    # Exact pre-step pose at each *individual* maximum. At a marked
    # instant, show the other two fingers at the same instant too.
    dense=np.memmap(p/'finish/trajectory.csv.poses',mode='r',dtype='<f8').reshape(-1,25)
    assert len(dense)==len(x) and np.max(abs(dense[:,0]-x[:,0]))<1.e-8
    event=[]
    for j,t0 in enumerate(peak_at):
        ix=int(np.argmin(abs(dense[:,0]-t0)))
        assert ix>0 and abs(dense[ix,0]-t0)<1.e-8
        dg.qpos[:]=dense[ix-1,1:];mj.mj_fwdPosition(mg,dg)
        pose=compact(dg.xpos[ids],dg.xmat[ids].reshape(-1,3,3))
        D0=float(-((dg.xpos[19]-O.xpos)@S)[2])
        angle=float(np.rad2deg(dg.qpos[23]-np.interp(r['milestone_s'],t,q[:,23])))
        candidates=[]
        for c in dg.contact:
            aa,bb=c.geom
            if mg.geom_bodyid[aa] in (19,20):aa,bb=bb,aa
            if mg.geom(aa).name.startswith('f'+str(j+1))and mg.geom_bodyid[bb]in (19,20)and c.dist<=0.:
                candidates.append(c.pos.tolist())
        assert candidates,(code,j)
        event.append(dict(q=pose.ravel().tolist(),t=float(t0),start_s=float(dense[ix-1,0]),depth=D0,
                       spin=angle,gap=float(Z.S['shoulder']-D0),force=f[ix,:,0].tolist(),torque=float(moment[ix]),
                       candidates=candidates,lead=j,dt_ms=1000.*x[ix,1]))
    assert abs(float(spin[-1])-r['net_nut_deg'])<1.e-4
    f=read(p/'finish/request.json');ph=np.genfromtxt(p/'finish/phases.csv',names=True,delimiter=',')
    ticks=[]
    for i,v in enumerate(ph):
        if v['duration']>0 and f['actions'][i][0]==6:
            ticks.append([int(i),float(v['t0']),float(v['duration'])])
    metrics=np.c_[t,D,spin,gap,recorded]
    e=motion['ends'];labels=motion['labels']
    pickup=float(r['pickup_s']);stage=float(r['milestone_s']);first=float(r['first_sample_thread']['s'])
    hold=float(r['hold']['duration_s'])
    start={str(x):float(y) for x,y in zip(labels[:17],np.r_[0.,e[:16]/1920.])}
    assert len(ticks)==r['n_turns']
    meta=dict(id=code,key=k,run_name=name,events=event,G=document['G_lip'],model=Z.spec['version'],result=r['outcome'],steps=int(check),
              socket=compact(O.xpos,S).tolist(),table=cfg['table'],first=first,transfer=pickup,stage=stage,
              start=start,settle=last-hold,held=hold,t=last,grips=ticks,mm=float(D[-1]),turn=float(r['net_nut_deg']),
              measured_peak=peak.tolist(),peak_t=peak_at.tolist(),min_force=float(r['hold']['stop_normal_sum_N'][0]),
              min_pairs=int(r['hold']['pin_sites_in_loaded_groups_min']),depth_gap=float(gap[-1]),
              clearance_mm=document['minimum_hand_fixture_mm'],anchor_angle=cfg['lead_deg'],tip=Z.S['plug_length'],
              meter=recorded[:,3].max(),release_steps=r['hold']['hand_contact_steps'],
              record=sha(p/'result.json'),sensor=sha(log/'2.f64'))
    # A and B may share a kinematic trajectory only if ALL pose and force data agree.
    kinematic=hashlib.sha256(payload.tobytes()+metrics.tobytes()).hexdigest()
    if kinematic not in clips:
        clips[kinematic]=dict(x=binary(encoded,'<u4'),trace=binary(metrics),n=len(t))
    meta.update(clips[kinematic]);meta['id_record']=kinematic
    # Runtime sliders contain float32 channels. Preserve the full-input checksum
    # above for source deduplication and a second one readable by an offline user.
    meta['packed_record']=hashlib.sha256(payload.tobytes()+metrics.astype('<f4').tobytes()).hexdigest()
    print(k,'frames',len(t),'final',round(D[-1],5),'draw gap ms',round(np.diff(t).max()*1.e3,2),'steps',check,flush=True)
    return meta
if __name__=='__main__':
    clips={}
    meta={'cases':[trial(k)for k in ['B4-C-16','B4-TE-16','B4-A-16','B4-B-16','B4-A-16G06','B4-B-16G06']]}
    meta['robot']=robot()
    meta['J']=outer('C');meta['T']=outer('TE')
    meta['empty']=[p for p in outer('A')if p['name']=='P26_lip']
    (dst/'meta.json').write_text(json.dumps(meta,separators=(',',':'),ensure_ascii=False,allow_nan=False))
    (dst/'raw.gz').write_bytes(gzip.compress(store,compresslevel=5,mtime=0))
    print('raw / gz',len(store),(dst/'raw.gz').stat().st_size,flush=True)
