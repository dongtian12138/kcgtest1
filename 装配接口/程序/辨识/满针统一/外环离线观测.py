"""Check phase observability without any new physics solves. Original
recorded hand, connector, cable at the action boundary used by the renderer.
An estimator sees only calibration, sensor images and nominal surfaces.
True placement is compared only after all measurements have been written.
"""
from 图像独立回读 import *
from 临界复算 import once
import ctypes as ct,struct,inspect,mujoco as mj
def renderer(m,p,r,second=False):
    import 光学接口 as backend
    src=inspect.getsource(backend.install)
    src=once(src,'    sdk=ct.CDLL(str(code))','    sdk=None')
    keep='            imgs={k:acquire(k,cable,4800+which)for k in optics}'
    assert src.count(keep)==1
    src=src[:src.index(keep)+len(keep)]+'''
            return imgs
        except Exception:
            raise
    return sample,signal,mode
'''
    if second:
        src=once(src,"    opt,=[u for u in params['inputs'].values()if u['tag']==request['condition']]",
                 "    opt=params['inputs']['放宽']")
    scope=dict(vars(backend));exec(compile(src,'<offline optical acquisition>','exec'),scope)
    return scope['install'](None,m,p,r)
def state(m,path):
    d=mj.MjData(m);flag=mj.mjtState.mjSTATE_INTEGRATION
    with path.open('rb')as f:
        tag,j,hz,sz=struct.unpack('<4i',f.read(16))
        assert tag==0x4c425236 and hz==7680 and sz==mj.mj_stateSize(m,flag)
        mj.mj_setState(m,d,np.frombuffer(f.read(sz*8),'<f8').copy(),flag)
        n=struct.unpack('<i',f.read(4))[0]
        assert 0<n<8192;f.seek(n*8,1)
        y=np.frombuffer(f.read(1280*8),'<f8').copy()
        assert y[22]==394550. and y[40]==32.
    mj.mj_kinematics(m,d)
    return j,d,y
def run(which='original'):
    v='P56';args=load(v);sys.path.insert(0,str(cmodel(v)/'finish'))
    from twin.dynamics import frame
    import 光学接口 as backend
    import 外环角观测 as phase
    root=D/'持握观测'/'独立图像'/which
    second=which=='rough'
    assert which in ['original','rough']
    report=[];targets=[];R={}
    for a,t,where in [('P56','01',''),('P55','05',''),('P57','13',''),('P58','03',''),('P59','17',''),
       ('P55','05','试段/monotone_stop/C_L05_178_228'),('P56','01','试段/monotone_stop/C_L01_178_213'),
       ('P58','03','试段/monotone_stop/C_L03_178_243'),('P58','03','试段/flank_span/C_L03_178_213'),
       ('P57','13','同抓/continuous_drive/flank_span/C_L13_223_243')]:
        t='C_L'+t
        p=paths(a,t)[0]
        if a not in R:
            m=mj.MjModel.from_binary_path(str(p/'start/live.mjb'))
            for k in ('data/surfaces.npz','finish/光学接口.py','twin/proof.py','twin/sensor.py','twin/harness.py'):
                assert sha(cmodel(v)/k)==sha(cmodel(a)/k)
            acquire,signal,tag=renderer(m,p,root,second)
            R[a]=(m,acquire,signal,tag,img(p/'pickup/depth.npz','fixture'))
        m,acquire,signal,tag,empty=R[a]
        folder=(D/a/where/'记录')if where else (p/'finish')
        for f in sorted(folder.glob('*.csv.at_*')):
            if not f.name.split('_')[-1].isdigit() or int(f.name.split('_')[-1])<145:continue
            meta=sha(f)
            if any(h['snapshot']==meta for h in report):continue
            j,d,y=state(m,f)
            addr=lambda x:x.ctypes.data_as(ct.POINTER(ct.c_double))
            filename=root/(meta+'.npz')
            if not filename.exists():
                exposure=acquire(addr(d.qpos),addr(d.mocap_pos),addr(d.mocap_quat),addr(y),j,d.time)
                np.savez_compressed(filename,**{k+'_'+z:sig for k,im in exposure.items()for z,sig in zip(['z','rays','matrix'],im)})
            views={i:img(filename,i) for i in ('wrist','fixed')}
            start=time.perf_counter()
            found=phase.infer(empty,views,*args,noise=float(signal[0]))
            report.append(dict(v=a,t=t,variant=where,action=j,snapshot=meta,measurement=sha(filename),noise=signal,unit=tag,
                               status=found,elapsed=time.perf_counter()-start))
            targets.append((m,f))
    write(root/'fit.json',report)
    errors=[]
    for z,(m,f) in zip(report,targets):
        j,d,_=state(m,f)
        A=(np.linalg.inv(frame(d,'ring'))@frame(d,'frozen_hand'))
        truth=float(np.rad2deg(np.arctan2(A[1,0],A[0,0]))%45)
        res=z['status'];err=None
        if res['valid']:
            err=float(period(res['phase']-truth));errors.append(abs(err))
        print(z['v'],z['t'],j,round(truth,2),res.get('phase'),None if err is None else round(err,2),[round(k.get('contrast',0.),3)for k in res['views'].values()],round(z['elapsed'],3),flush=True)
        z.update(reference=truth,error=err)
    write(root/'check.json',dict(images=report,method=sha(Path(phase.__file__)),acquire=sha(Path(backend.__file__)),
                                      script=sha(Path(__file__)),independent=False,physics=False,measurement=which))
    if errors:print('n',len(errors),len(report),'errors',np.quantile(errors,[.5,.90,1.]))
if __name__=='__main__':assert __debug__;run(*sys.argv[1:])
