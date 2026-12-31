"""Re-evaluate the exact paired depth observations of a controller trial.
At the earlier decision, render the same two sensors in a read-only replay,
using only a preceding cable packet at the same timestamp as a recorded pose.
The earlier camera observations are counterfactual, not actual controller data.
"""
import sys,os,time,json,ctypes as ct
from pathlib import Path
import numpy as np,mujoco as mj
here=Path(__file__).resolve().parent;sys.path[:0]=[str(here.parent),str(here.parent/'并行')]
from 整程 import read,sha
from 同起点 import table
def paired(o):
    v=list(o['readings'].values())
    return len(v)==2 and all(
        p['status']=='unconfirmed'and abs(p['minimum_mm'])<=p['margin_mm']and abs(p['center_mm'])<=p['margin_mm']for p in v)
def historical(file,out):
    data=read(file);counts={};rows=[]
    for r in data['records']:
        s=r['inspection']
        label='both'if paired(s)else 'occluded'if any(k['status']=='unknown'for k in s['readings'].values())else 'outside'
        counts[label]=counts.get(label,0)+1
        rows.append(dict(number=r['number'],lab=r['env'],level=r['level'],status=s['status'],two_views=label))
    assert sum(counts.values())==32
    (out/'原成功例双视图.json').write_text(json.dumps(dict(input=sha(file),negative_screen=data['counts'],pair=counts,records=rows,code=sha(Path(__file__))),indent=1,ensure_ascii=False)+'\n')
    print('old checks',counts)
def review(m,p,items,r):
    from twin.estimate import fit_rim
    from twin.route import CENTER
    from 视觉止口 import assess
    empty=p/'pickup/depth.npz'
    with np.load(empty)as a:reference=[a['fixture_'+k].copy()for k in ('z','rays','matrix')]
    store=items/'optics.jsonl'
    assert store.exists()
    num=r['read'];raw=items/('exposure_'+str(num)+'.npz')
    with np.load(raw)as x:
        inputs={k:tuple(x[k+'_'+v].copy()for v in ('z','rays','matrix'))for k in ['wrist','fixed']}
    pars=read(m/'finish/protocol.json')['inputs'];h,=[c['camera']for c in pars.values()if c['tag']==r['mode']]
    times=[]
    for i in range(7):
        t=time.perf_counter()
        u=assess(reference,inputs,CENTER,fit_rim,r['profile'],h)
        times.append(time.perf_counter()-t)
    assert u==r['evidence']
    old=paired(u);clear=None;after=old
    if 'depth_step'in r:
        from 双侧余隙 import test
        assert sha(m/'finish/双侧余隙.py')==sha(here/'双侧余隙.py')
        before,clear,after=test(u,h[1])
        assert before==r['prior']==old and clear==r['clear'] and r['depth_step']==h[1]
    assert after==r['compatible']
    return dict(clock=r['clock'],read=num,sensors=r['evidence'],compatible=after,prior=old,clear=clear,condition=r['mode'],
          profile=r['profile'],snapshot=sha(raw),original_empty=sha(empty),driver_log=sha(store),capture_and_processing_s=r['cost_s'],
          repeated_estimation_s=times)
def earlier(model,r,run,out):
    import drive
    from native import build
    from twin import harness
    from twin.dynamics import frame
    from 光学接口 import install
    from 开手复测 import restore
    with np.load(r/'start/carry.npz')as a:
        m,d=drive.read(r/'start','live',a);w=a['wire'].copy()
    obs,_=install(build(),m,r,out)
    trials=table(run/'trace.csv.regrasp');action=int(next(v['open']for v in trials if int(v['original'])and not int(v['repeat'])))
    t=float(next(e['t1'] for e in table(run/'trace.csv.forces')if int(e['index'])==action))-.5
    xy=run/'trace.csv.poses';wire=run/'loom.f64'
    u=np.memmap(wire,'<f8','r',shape=(wire.stat().st_size//1920,240));q=np.memmap(xy,'<f8','r',shape=(xy.stat().st_size//248,31))
    s=u[np.searchsorted(u[:,0],t+1.e-8,side='right')-1]
    assert -1.e-7<t-s[0]<1./240.+1.e-6
    idx=np.searchsorted(q[:,0],s[0]-1.e-8);assert abs(s[0]-q[idx,0])<1.e-7
    d.qpos[:]=q[idx,1:];mj.mj_kinematics(m,d)
    x=restore(s,w,frame(d,'instrumented_tool')[:3,:3],harness.nodes)
    ptr=lambda a:a.ctypes.data_as(ct.POINTER(ct.c_double))
    k=obs(ptr(d.qpos),ptr(d.mocap_pos),ptr(d.mocap_quat),ptr(x),action,float(s[0]));assert k in (0,1)
def run(m,r,work,out,kind):
    sys.path[:0]=[str(m/'finish'),str(m)]
    out.mkdir(exist_ok=True,parents=True)
    if kind=='historical':historical(out/'M2正例.json',out);return
    trace='trajectory.csv'if kind=='full'else 'trace.csv'
    archive=work/'finish'if kind=='full'else work
    camera=work.parent/(work.name+'-meter')/'camera'if kind=='full'else work/('earlier'if kind=='earlier'else 'camera')
    if kind=='earlier'and not (camera/'optics.jsonl').exists():earlier(m,r,work,camera)
    from 开手光学 import associate
    rows=[json.loads(line)for line in (camera/'optics.jsonl').read_text().splitlines()if line.strip()]
    captures=[review(m,r,camera,shot)for shot in rows]
    votes=archive/(trace+'.regrasp');obs=table(votes)
    records=associate(captures,obs,table(archive/(trace+'.forces')),kind=='earlier')
    result=records[-1].copy()
    lag=result['elapsed_before_decision_s']
    result.update(case=r.name,kind=kind,active=kind!='earlier',exposures=records,matcher=sha(here/'开手光学.py'),
        mount=sha(Path(os.environ['J35_REPLAY_DISPLAY'])/'腕座.js'),code=sha(Path(__file__)),record=sha(votes),
        source={k:sha(m/'finish'/k)for k in ('continuous.cpp','光学接口.py','视觉止口.py','后环测高.py','protocol.json')})
    (out/(r.name+'_'+kind+'.json')).write_text(json.dumps(result,indent=1,ensure_ascii=False,allow_nan=False)+'\n')
    print(r.name,kind,lag,result['compatible'],[i.get('minimum_mm')for i in result['sensors']['readings'].values()],np.median(result['repeated_estimation_s']))
if __name__=='__main__':
    assert __debug__
    run(*[Path(f).resolve()for f in sys.argv[1:5]],sys.argv[5])
