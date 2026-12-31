"""Load the previously verified high-rate logs from their XZ archives into
memory without a disk copy. Other alignments use their own camera bases.
The trial remains frozen. No image resampling and no controller changes."""
from pathlib import Path
import numpy as np,sys,json,hashlib,lzma,os
here=Path(__file__).resolve().parent
from 间隙分辨力 import read,sha,model_api
from 双侧余隙 import test
def archive(e,name,key,w):
    folder=e/'原始流存档'/name;src=name+'/'+key;rank=read(folder/'inventory.json')[src]
    raw=folder/(src+'.xz')
    assert sha(raw)==rank['archive']
    with lzma.open(raw,'rb')as f:buf=f.read()
    assert len(buf)==rank['n'] and hashlib.sha256(buf).hexdigest()==rank['sha']
    return np.frombuffer(buf,dtype='<f8').reshape(-1,w)
def evaluate(e,tag,ev):
    sys.path[:0]=[str(e/'A/模型/finish'),str(e/'A/模型'),str(here.parent)]
    from twin import harness
    from twin.dynamics import frame
    from twin.route import CENTER
    from twin.estimate import fit_rim
    from 视觉止口 import assess
    from 开手复测 import restore
    import 光学接口 as api,drive
    import mujoco as mj
    t=e/'整程'/tag;cam=e/'整程'/(tag+'-meter')/'camera'
    shot=read(cam/'optics.jsonl');clock=shot['clock']
    coords=archive(e,tag,'finish/trajectory.csv.poses',31)
    index=np.searchsorted(coords[:,0],clock-1e-8)
    assert abs(coords[index,0]-clock)<1e-7
    pose=coords[index,1:].copy();del coords
    lines=archive(e,tag,'harness.f64',240)
    k=np.searchsorted(lines[:,0],clock+1e-8,side='right')-1
    dt=clock-lines[k,0];assert -1e-7<dt<1./240.+1.e-8
    tx=lines[k].copy();del lines
    with np.load(t/'start/carry.npz')as q:
        m,d=drive.read(t/'start','live',q);w=q['wire'].copy()
    d.qpos[:]=pose;d.time=clock;mj.mj_kinematics(m,d)
    wire=restore(tx,w,frame(d,'instrumented_tool')[:3,:3],harness.nodes)
    line=harness.occluder(wire);S=frame(d,'socket')
    nominal=15.0114+float((frame(d,'instrumented_tool')[:3,3]-S[:3,3])@S[:3,2])
    assert abs(nominal)<.002
    acquire,empty,profile,signal=model_api(api)(d,m,t,e/'成像核对')
    snap=cam/('exposure_'+str(shot['read'])+'.npz');n=4800+shot['read'];match={}
    with np.load(snap)as f:
        for label in ['wrist','fixed']:
            z,u,T=acquire(label,line,n,0.)
            assert np.array_equal(u,f[label+'_rays'])and np.array_equal(T,f[label+'_matrix'])
            match[label]=dict(total=int(z.size),different=int((z!=f[label+'_z']).sum()))
    rows=[]
    for gap in [nominal,0.,.025,.05,.10,.15,.20]:
        checks=[]
        for j in range(24):
            shot0={k:acquire(k,line,n+j,gap-nominal)for k in ['wrist','fixed']}
            z=assess(empty,shot0,CENTER,fit_rim,profile,signal)
            if j==0 and gap==nominal:assert z==shot['evidence']
            a,b,c=test(z,signal[1])
            checks.append(dict(sample=j,old=a,clear=b,new=c,
              min_pair=[q.get('minimum_mm')for q in z['readings'].values()],center_pair=[q.get('center_mm')for q in z['readings'].values()]))
        rows.append(dict(gap_mm=gap,count=len(checks),original=sum(r['old']for r in checks),clear=sum(r['clear']for r in checks),
                         compatible=sum(r['new']for r in checks),observations=checks))
        print(tag,round(gap,5),rows[-1]['original'],rows[-1]['clear'],rows[-1]['compatible'],flush=True)
    o=dict(trial=tag,scored=False,source=sha(snap),code=sha(Path(__file__)),renderer=sha(here/'间隙分辨力.py'),rule=sha(here/'双侧余隙.py'),
        observations=rows,logged_position=nominal,cable_age_ms=1000.*float(dt),matched_depth=match,static_only=True)
    folder=ev/'余隙';(folder/(tag+'_受载姿态.json')).write_text(json.dumps(o,indent=1,allow_nan=False)+'\n')
if __name__=='__main__':assert __debug__;evaluate(Path(sys.argv[1]).resolve(),sys.argv[2],Path(sys.argv[3]).resolve())
