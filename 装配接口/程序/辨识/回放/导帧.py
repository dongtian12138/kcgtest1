"""Assemble registered L 24-Hz frames from new, audited runs.
No use of original M2 motion, wire or results in the solver or scene."""
from pathlib import Path
import sys,os,json,argparse,hashlib,csv,gzip,base64,shutil
import numpy as np
from scipy.spatial.transform import Rotation
from 硬件 import script,encode,read,sha
def compact(t):
    q=Rotation.from_matrix(t[...,:3,:3].reshape(-1,3,3)).as_quat().reshape(*t.shape[:-2],4)
    return np.concatenate((t[...,:3,3],q),axis=-1)
def pack(L,model,run,evidence,out):
    name=run.name;row=read(evidence/'整程'/(name+'.json'))
    assert row['name']==name and row['animation_input']==sha(run/'姿态.npz')and row['retained']==sha(run/'校验清单.json')
    assert all(sha(run/k)==digest for k,digest in read(run/'校验清单.json').items())
    meta=read(model/'model_provenance.json');v=meta['target']
    assert row['model']==sha(model/'model_provenance.json')and row['variant']==v
    sys.path[:0]=[str(model),str(model/'finish'),str(L/'场景'),str(L/'工具')]
    from twin.clearance import transforms,flip
    from twin.arm import H_B,B_W,G
    from 紧凑 import packed,unpack
    # This process handles only one geometry per invocation.
    import twin.clearance as physical
    assert Path(physical.__file__).resolve()==model/'twin/clearance.py'
    plan=read(run/'分段.json');wire=read(run/'harness.json');cfg=read(run/'pickup/parameters.json')
    assert plan['姿态Hz']==24 and wire['core_count']==32
    grip=read(run/'pickup/prefix.json')
    with np.load(run/'姿态.npz',allow_pickle=False)as s:
        q=s['q'].T.astype('d');clock=s['seconds'];n=len(q);T=transforms(np.c_[clock,q])
        core=T[:,-1]@flip;nut=core.copy()
        nut[:,:3,:3]=core[:,:3,:3]@Rotation.from_rotvec(np.c_[np.zeros((n,2)),q[:,29]]).as_matrix()
        nut[:,:3,3]+=core[:,:3,2]*q[:,28:29]
        pose=compact(np.concatenate([T[:,:-1],core[:,None],nut[:,None]],axis=1))
        xyz=s['wire'].transpose(2,0,1).astype('d');direction=s['frame'].transpose(2,0,1).astype('d')
        local=(xyz-core[:,None,:3,3])@core[:,:3,:3]
        deviation=np.linalg.norm(local-local[0],axis=2).max(1)
        tip=s['cable_load'].T
        names=s['labels'].tolist();assert len(names)==26
        chan=s['channels'].transpose(2,0,1);assert chan.shape==(n,26,3)
        assert np.max(abs(np.linalg.norm(direction,axis=2)-1.))<1.e-5
        assert np.max(abs(np.linalg.norm(np.diff(xyz,axis=1),axis=2).sum(1)-550.))<.001
        r=np.c_[clock,s['extra'].T,np.linalg.norm(tip[:,:3],axis=1),1000.*np.linalg.norm(tip[:,3:],axis=1),deviation,chan.reshape(n,-1),s['valid']]
        assert r.shape==(n,87)and np.isfinite(r).all()
    v0=np.concatenate([pose.reshape(n,-1),xyz.reshape(n,-1),direction.reshape(n,-1)],axis=1)
    scale=np.r_[np.tile([20.]*3+[32766.]*4,23),np.full(99,20.),np.full(96,32766.)]
    assert v0.shape==(n,356)and np.max(abs(v0*scale))<32767.5
    quant=np.rint(v0*scale).astype('<i2')
    diff=np.diff(quant,axis=0,prepend=np.zeros_like(quant[:1])).astype('<i2')
    assert np.array_equal(quant,np.cumsum(diff,dtype='<i2',axis=0))
    bits=packed(r,diff)
    assert unpack(bits,n)==r.astype('<f4').tobytes()+np.ascontiguousarray(diff.T).tobytes()
    maxerr=float(np.max(abs(quant[:,161:260]/20.-xyz.reshape(n,-1))))
    assert maxerr<=.02500000001
    peaks=r[:,8+3*22:8+3*23].max(axis=0)
    assert np.allclose(peaks,row['forces']['峰N'],atol=1.e-4,rtol=0.),(peaks,row['forces']['峰N'])
    proof=read(run/'峰值定位.json')['峰值事件']['对连接器合力N']
    if (run/'固定侧.json').exists():fixture=read(run/'固定侧.json')
    else:
        assert not read(run/'载荷限值.json')['触及法兰']
        fixture=dict(接触秒=0.,首次接触秒=None)
    stats=row['force_check'] or {}
    data=dict(id=name,variant=v,n=n,shuffle=1,rate=24,gravity=grip['request']['gravity'],lab=row['lab'],condition=row['level'],
        key=row['case'],duration=row['elapsed'],end=row['elapsed'],join=plan['进入秒'],groups=names,stages=plan['阶段'],
        markers=[G.reshape(-1).tolist(),(H_B@B_W).reshape(-1).tolist()],socket=compact(np.array(cfg['socket'])).tolist(),
        orbit=read(run/'orbit.json')if (run/'orbit.json').exists()else None,layout=wire['name'],fan=wire['fan_radius_mm'],
        cores=32,radius=wire['radius_mm'],exactPeak=proof,result=row['grade'],reason=row['reason'],evidence=row['retained'],
        sha=row['receipt']['trial_manifest'],summary=dict(末窗最低止口N=stats.get('stop_min_N')),fixture=fixture,
        alarms=read(run/'报警.json')if(run/'报警.json').exists()else[],full=row['forces'],handwire=row['hand_cable']['交叠记录数'])
    path=out/'回放数据'/(name+'.js');script(path,'K_FRAME',dict(data=data,clip=encode(bits)))
    return dict(id=name,n=n,source=row['animation_input'],payload=sha(path),proof=sha(evidence/'整程'/(name+'.json')),
        model=row['model'],clock=24,force_channel_count=26*3,cable_nodes=33,cable_frames=32,maximum_coordinate_error_mm=maxerr,
        unquantized_wire_len_max_error_mm=float(np.max(abs(np.linalg.norm(np.diff(xyz,axis=1),axis=2).sum(1)-550.))),
        peak_fidelity_N=float(np.max(abs(peaks-row['forces']['峰N']))),assembler=sha(Path(__file__)),codec=sha(L/'场景/紧凑.py'))
def publish(evidence,dest):
    items=[]
    for f in sorted((evidence/'导帧').glob('*.json')):
        s=read(f);row=read(evidence/'整程'/(s['id']+'.json'))
        assert s['proof']==sha(evidence/'整程'/(s['id']+'.json'))and s['id']==row['name']
        items.append(dict(id=s['id'],variant=row['variant'],lab=row['lab'],condition=row['level'],key=row['case'],
            result=row['grade'],number=row['code'],frames=s['n'],peak=max(row['forces']['峰N'])))
    assert len({x['id']for x in items})==len(items)and items
    script(dest/'回放数据/目录.js','K_RUNS',items)
    return len(items)
if __name__=='__main__':
    if not __debug__:raise SystemExit('checks require assertions')
    a=argparse.ArgumentParser(description=__doc__)
    for key in ('project','models','archive','evidence','dest'):a.add_argument(key,type=Path)
    a.add_argument('--case');a.add_argument('--index',action='store_true')
    args=a.parse_args();f=args.evidence/'导帧'
    if args.case:
        f.mkdir(parents=True,exist_ok=True)
        v=args.case.split('_')[0];m=(args.models/v/'模型').resolve()
        rec=pack(args.project.resolve(),m,args.archive/args.case,args.evidence,args.dest)
        (f/(args.case+'.json')).write_text(json.dumps(rec,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
        print(rec['id'],rec['n'],rec['maximum_coordinate_error_mm'])
    if args.index:print('catalog',publish(args.evidence,args.dest))
