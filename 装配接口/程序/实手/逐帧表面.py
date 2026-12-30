"""Verify a witness point on each detailed surface at every original
nonzero finger load. Records are an upper bound on the *closest* separation,
not a pointwise estimate of contact pressure or a force correction.
"""
from pathlib import Path
import numpy as np,os,argparse,tempfile,sys,subprocess as sp,json,hashlib,time
import ctypes as C
import fcl,mujoco as mj
from 触面读回 import sha,read,obj
here=Path(__file__).resolve().parent
code=Path(__file__).with_suffix('.cpp')
def bind(path,asan=False):
    sdk=Path(mj.__file__).resolve().parent;exe=path/'test.so'
    flags=['-O3','-ffp-contract=off','-std=c++17','-fPIC','-shared','-Wall','-Wextra','-D_GLIBCXX_ASSERTIONS']
    if asan:flags+=['-fsanitize=undefined,bounds','-fno-sanitize-recover=all']
    sp.run(['g++',*flags,str(code),'-I'+str(sdk/'include'),str(sdk/'libmujoco.so.3.3.7'),'-Wl,-rpath,'+str(sdk),'-o',str(exe)],check=True)
    lib=C.CDLL(str(exe));P=C.c_void_p;I=C.c_int;D=C.c_double
    for name,args,res in [('open_check',[P],P),('surface',[P,I,I,P,I,P,I],I),('read_states',[P,P,P,I,D,P],I),
                ('close_check',[P],None),('primitive_test',[P,P,P],I),('reset_record',[P],None)]:
        func=getattr(lib,name);func.restype=res;func.argtypes=args
    return lib
def primitives(lib):
    # Independent FCL distance and true triangle intersection at arbitrary
    # angles, plus parallel, puncturing, coplanar and endpoint cases.
    from scipy.spatial.transform import Rotation
    rng=np.random.default_rng(59935)
    x0=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
    q0=np.array([[.3,.2,-1.],[.3,.2,1.],[.35,.28,0.]])
    count=0;error=0.;nz=0
    for A,B in [(x0,x0+.1),(x0,x0+np.array([.4,.1,0.])),(x0,x0+np.array([.9,.6,0.])),(x0,q0)]+[(rng.normal(size=(3,3)),rng.normal(size=(3,3)))for _ in range(300)]:
        a=obj(A,np.array([[0,1,2]],dtype='i'));b=obj(B,np.array([[0,1,2]],dtype='i'))
        hit=fcl.collide(a,b,fcl.CollisionRequest(num_max_contacts=1),fcl.CollisionResult())
        dist=0. if hit else fcl.distance(a,b,fcl.DistanceRequest(),fcl.DistanceResult())
        r=np.zeros(7);assert not lib.primitive_test(A.ctypes.data,B.ctypes.data,r.ctypes.data)
        error=max(error,abs(dist-r[0]));nz+=int(dist>1.e-10)
        assert abs(dist-r[0])<1.e-7 and abs(np.linalg.norm(r[1:4]-r[4:])-r[0])<1.e-10,(r,dist)
        count+=1
    return dict(checked=count,disjoint=nz,maximum_mm=error)
def digest(p):return sha(p) if p.exists()else None
def dense_poses(p,stage,nq):
    if stage==0:
        f=p/'pickup/coordinates.npz'
        with np.load(f,allow_pickle=False)as s:return np.vstack([s[f'stage_{j}'][:,:nq+1]for j in range(len(s.files))]),f
    if stage==1:
        f=p/'start/poses.npy'
        return np.load(f,mmap_mode='r',allow_pickle=False)[:,:nq+1],f
    f=p/'finish/trajectory.csv.poses'
    return np.memmap(f,'<f8','r').reshape(-1,nq+1),f
def gather(lib,m,h,model,p,save,meta,eps=.010):
    start=time.perf_counter()
    link=['f1Link3','f2Link2','f3Link3','instrumented_tool','ring'];names=['finger_'+n for n in link[:3]]+['body','nut']
    src=model/'data/surfaces.npz';plan=read(p/'input.json')
    assert sha(src)==plan['source']['data/surfaces.npz']
    with np.load(src,allow_pickle=False)as mesh:
        for i,(k,b)in enumerate(zip(names,link)):
            v=np.ascontiguousarray(mesh[k+'_v'],dtype='d');t=np.ascontiguousarray(mesh[k+'_f'],dtype='i')
            if k=='body':v=v*[-1.,1.,-1.]
            assert v.shape[1]==t.shape[1]==3 and np.isfinite(v).all() and t.min()>=0 and t.max()<len(v)
            assert lib.surface(h,i,m.body(b).id,v.ctypes.data,len(v),t.ctypes.data,len(t))==0
            del v,t
    meter=p.with_name(p.name+'-meter');summary=read(meter/'summary.json')
    assert sha(p/'result.json')==summary['evidence_sha']
    levels=[0.,1.,5.,20.];items=[];streams=[]
    total=0
    for stage,tag in enumerate(('transfer','entry','finish')):
        if tag not in summary['stages']:continue
        s=summary['stages'][tag];raw=meter/f'{stage}.f64';assert sha(raw)==s['file_sha256']
        x=np.memmap(raw,'<f8','r').reshape(-1,22);q,file=dense_poses(p,stage,m.nq)
        assert len(x)==len(q)==s['steps'];total+=len(q)
        if stage==2:
            with np.load(p/'start/carry.npz',allow_pickle=False)as c:initial=c['live'][:m.nq+1].copy()
        t=np.zeros((len(q),3,5),dtype='d')
        lib.reset_record(h);checksum=hashlib.sha256()
        for j in range(0,len(q),16384):
            k=min(j+16384,len(q))
            if stage==2:
                pos=np.vstack((initial,q[:k-1])) if not j else q[j-1:k-1]
            else:pos=q[j:k]
            Q=np.ascontiguousarray(pos[:,1:m.nq+1]);force=np.ascontiguousarray(x[j:k,4::6])
            assert Q.dtype==np.dtype('<f8')and force.shape==(k-j,3)and (force>=0.).all()
            assert np.max(abs(x[j:k,0]-x[j:k,1]-pos[:,0]))<2.e-6
            assert lib.read_states(h,Q.ctypes.data,force.ctypes.data,k-j,eps,t[j:k].ctypes.data)==0
            checksum.update(t[j:k].tobytes())
        streams.append(dict(phase=tag,steps=len(q),load_sha=sha(raw),geometry_record=sha(file),witness_sha=checksum.hexdigest()))
        for j in range(3):
            F=x[:,4+j*6]
            for k,a in enumerate(levels):
                v=(F>0.)&(F>=a)
                if k<3:v&=F<levels[k+1]
                N=int(v.sum())
                if not N:continue
                b=t[:,j,0];mode=t[:,j,1];n=int(np.where(v,b,-1.).argmax());u=int(np.where(v&(mode==2),b,-1.).argmax())
                true=float(b[u])if mode[u]==2 and v[u]else 0.
                assert b[n]<=max(eps,true+.0005)+1.e-10
                tick=int(np.where(v,F,-1.).argmax())
                obj=t[n,j]
                i=u if true else n
                prev=(q[i]if stage!=2 else q[i-1]if i else initial)
                items.append(dict(phase=tag,simulation_digit=j+1,kit=3-j if m.nq==30 else None,lower_N=a,
                    active_frames=N,reused=int(np.sum(v&(mode==0))),short_search=int(np.sum(v&(mode==1))),exhaustive=int(np.sum(v&(mode==2))),
                    upper_mm=float(b[n]),lower_mm=true,certifiable_mm=max(eps,true+.0005),peak_N=float(F[tick]),peak_upper_mm=float(b[tick]),
                    tick=i,time_s=float(x[i,0]),frame_N=float(F[i]),target=link[int(t[i,j,2])+3],
                    hand_triangle=int(t[i,j,3]),work_triangle=int(t[i,j,4]),witness_frame=prev.tolist()))
        print(p.name,tag,len(q),[(j+1,round(max([v['upper_mm']for v in items if v['phase']==tag and v['simulation_digit']==j+1]or[0]),6))for j in range(3)],round(time.perf_counter()-start,1),flush=True)
        del t,x,q
    assert total==summary['measured_steps'] and all(i['reused']+i['short_search']+i['exhaustive']==i['active_frames']for i in items)
    rec=dict(driver=sha(Path(__file__)),code=sha(code),model=sha(model/'model_provenance.json'),surface=sha(src),primitive_test=meta,
             trial=p.name,source=summary['evidence_sha'],steps=total,active_finger_frames=sum(i['active_frames']for i in items),threshold_mm=eps,
             max_gap_upper_mm=max([i['upper_mm']for i in items]or[0.]),max_gap_lower_mm=max([i['lower_mm']for i in items]or[0.]),bands=items,series=streams)
    save.mkdir(exist_ok=True,parents=True)
    (save/(p.name+'.json')).write_text(json.dumps(rec,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    return rec
def main(model,runs,out,debug,eps):
    with tempfile.TemporaryDirectory()as d:
        lib=bind(Path(d),debug);meta=primitives(lib);print(meta,flush=True)
        for p in runs:
            native=p/'start/live.mjb'
            m=mj.MjModel.from_binary_path(str(native))if native.is_file()else mj.MjModel.from_xml_path(str(model/'data/grasp.xml'))
            assert m.nq in (24,30)
            h=lib.open_check(m._address);assert h
            try:gather(lib,m,h,model,p,out,meta,eps)
            finally:lib.close_check(h)
if __name__=='__main__':
    if not __debug__:raise SystemExit('Do not disable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',type=Path);p.add_argument('runs',type=Path,nargs='+');p.add_argument('--out',required=True,type=Path)
    p.add_argument('--bounds',action='store_true');p.add_argument('--eps-mm',type=float,default=.010)
    a=p.parse_args();main(a.model,a.runs,a.out,a.bounds,a.eps_mm)
