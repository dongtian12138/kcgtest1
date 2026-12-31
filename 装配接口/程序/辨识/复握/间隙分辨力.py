"""Frozen-scene sensor experiment. Translate the two rendered parts
together along the socket axis. This does not simulate guided motion,
threading or support. Neither the true displacement nor any masks enter
the two measured gap estimates. Scene calibration and the archived empty
fixture stay fixed. Only read noise, missing returns and image quantization
are replayed. The cable is reconstructed at the preceding harness packet."""
from pathlib import Path
import csv,os,sys,json,hashlib,inspect
import numpy as np,mujoco as mj
here=Path(__file__).resolve().parent
from 双侧余隙 import test
def read(p):return json.loads(p.read_text())
def sha(p):
    with p.open('rb')as s:return hashlib.file_digest(s,'sha256').hexdigest()
def model_api(func):
    src=inspect.getsource(func.install)
    # Reuse the native occlusion and finite noise code, omitting callbacks.
    src=src.split('    tp=ct.POINTER')[0]
    src=src.replace('    sdk=ct.CDLL(str(code))','')
    src=src.replace('    d=mj.MjData(m)','    d=code')
    src=src.replace('    def acquire(name,cable,number):','    cache={}\n    def acquire(name,cable,number,move):')
    start=src.index('        dz=tile.dirs')
    end=src.index('        if wrist:',start)
    src=src[:start]+'''        T=T.copy();N=N.copy()
        T[:3,3]+=S[:3,2]*move;N[:3,3]+=S[:3,2]*move
        if (name,move)not in cache:
'''+''.join('    '+t+'\n'for t in src[start:end].splitlines())+'''            cache[name,move]=depth
        depth=cache[name,move]
'''+src[end:]
    src+='    return acquire,empty,profile,signal\n'
    env=dict(vars(func));exec(compile(src,'<fixed-view>','exec'),env)
    return env['install']
def run(e,v):
    sys.path[:0]=[str(e/'A/模型/finish'),str(e/'A/模型'),str(here.parent)]
    from twin import harness
    from twin.dynamics import frame
    from twin.route import CENTER
    from twin.estimate import fit_rim
    from 视觉止口 import assess
    from 开手复测 import restore
    import 光学接口 as api,drive
    t=e/'整程/A_L09';cam=e/'整程/A_L09-meter/camera'
    step=read(cam/'optics.jsonl');clock=step['clock']
    pos=np.memmap(t/'finish/trajectory.csv.poses','<f8',mode='r').reshape(-1,31)
    harnesses=np.memmap(t/'harness.f64','<f8',mode='r').reshape(-1,240)
    j=np.searchsorted(pos[:,0],clock-1e-8);index=np.searchsorted(harnesses[:,0],clock+1e-8,side='right')-1
    assert abs(pos[j,0]-clock)<1.e-7 and 0<=clock-harnesses[index,0]<1./240.+1e-8
    with np.load(t/'start/carry.npz')as q:
        m,d=drive.read(t/'start','live',q);w=q['wire'].copy()
    d.qpos[:]=pos[j,1:];d.time=clock;mj.mj_kinematics(m,d)
    wire=restore(harnesses[index],w,frame(d,'instrumented_tool')[:3,:3],harness.nodes)
    line=harness.occluder(wire);S=frame(d,'socket')
    gap=15.0114+float((frame(d,'instrumented_tool')[:3,3]-S[:3,3])@S[:3,2])
    assert .15<gap<.16
    acquire,empty,profile,signal=model_api(api)(d,m,t,e/'成像核对')
    N=4800+step['read'];obs={}
    with np.load(cam/'exposure_228.npz')as store:
        for name in ['wrist','fixed']:
            z,rays,M=acquire(name,line,N,0.)
            assert np.array_equal(store[name+'_rays'],rays)and np.array_equal(store[name+'_matrix'],M)
            zr=store[name+'_z']
            obs[name]=dict(total=int(z.size),same=int((zr==z).sum()),different=int((zr!=z).sum()))
    ref={name:acquire(name,line,N,0.)for name in ('wrist','fixed')}
    cold=assess(empty,ref,CENTER,fit_rim,profile,signal)
    print('original',gap,obs,[q.get('minimum_mm')for q in cold['readings'].values()],flush=True)
    for k,a in cold['readings'].items():
        assert abs(a['minimum_mm']-step['evidence']['readings'][k]['minimum_mm'])<.01
    rows=[];summary=[]
    for delta in [0.,.025,.05,.10,.15,gap,.20,.30,.45]:
        group=[]
        for sample in range(24):
            shots={k:acquire(k,line,N+sample,delta-gap)for k in ['wrist','fixed']}
            z=assess(empty,shots,CENTER,fit_rim,profile,signal)
            old,sep,new=test(z,signal[1])
            group.append(dict(gap_mm=delta,draw=sample,earlier=int(old),clear=int(sep),updated=int(new),
                wrist_mm=z['readings']['wrist'].get('minimum_mm'),fixed_mm=z['readings']['fixed'].get('minimum_mm')))
        rows+=group
        report=dict(gap_mm=delta,count=len(group),original=sum(r['earlier']for r in group),
                   clear=sum(r['clear']for r in group),updated=sum(r['updated']for r in group))
        summary.append(report);print(report,flush=True)
    dst=v/'余隙';p=dst/'同一姿态.csv'
    with p.open('w')as f:
        write=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n');write.writeheader();write.writerows(rows)
    doc=dict(scored=False,snapshot=sha(cam/'exposure_228.npz'),program=sha(Path(__file__)),source=sha(Path(api.__file__)),
      comparator=sha(here/'双侧余隙.py'),static_only=True,shared_calibration=True,physical_replay=False,nominal_gap_mm=gap,
      texture=obs,reference=cold,offset_ms=1000*float(clock-harnesses[index,0]),table=sha(p),summary=summary)
    p.with_suffix('.json').write_text(json.dumps(doc,indent=1,allow_nan=False,default=lambda x:x.item())+'\n')
if __name__=='__main__':assert __debug__;run(*[Path(k).resolve()for k in sys.argv[1:3]])
