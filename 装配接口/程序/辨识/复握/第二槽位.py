"""Post-hoc slot estimate from the wrist component of the very same
two-view residual-gap images. No additional camera or synthetic key angle."""
from pathlib import Path
import json,numpy as np,sys,hashlib,os,math,csv,time
def h(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def read(f):return json.loads(f.read_text())
def table(f):
    with f.open()as s:return list(csv.DictReader(s))
def inspect(z,dest):
    e=z/'新策略/终检版';m=e/'对槽同姿/carry/模型';root=e/'对槽/TE/TE_L09'
    sys.path[:0]=[str(m),str(m/'finish')]
    from twin import rays
    from twin.route import CENTER
    from twin.estimate import fit_rim
    from 后环测高 import points
    from 腕机估角 import scan,wrap
    snap=z/'记录/TE_L09/pickup/depth.npz'
    with np.load(snap)as f:empty=[f['fixture_'+k].copy()for k in ('z','rays','matrix')]
    origin,basis,_,_=fit_rim(points(empty,CENTER),True)
    axes=np.eye(4);axes[:3,:3]=basis;axes[:3,3]=origin
    rel=table(root/'trace.csv.reset')[0];base=float(rel['inward_deg']);first=.5*(int(rel['open'])-1)
    primary=read(root.parent/'build.json')
    assert primary['source']['finish/腕机估角.py']==h(m/'finish/腕机估角.py')
    out=[]
    for tag,p in [('original',root)]+[(k,e/'对槽同姿'/k/'TE_L09')for k in ('replay','carry','paced')]:
        camera=p/'camera/exposure_228.npz';info=read(p/'camera/optics.jsonl')
        assert info['read']==228 and not info['compatible']
        with np.load(camera)as g:raw=[g['wrist_'+k].copy() for k in ('z','rays','matrix')]
        result=scan(raw,empty,CENTER,axes,31.,fit_rim,rays)
        minutes={k:v['minimum_mm']for k,v in info['evidence']['readings'].items()}
        result.update(tag=tag,load=h(camera),gap=minutes,exposure=info['clock'],consumed=False)
        if result['why']=='measured':
            delta=wrap(result['angle']-first)
            plan=base+delta;spare=float(rel['span_deg'])-plan
            result.update(observed_deg=delta,inward_deg=plan,remaining_deg=spare,original_span=17.5,proof_deg=5.5,
                stroke_if_regripped=spare-5.5,stable_estimate=result['sector_delta']<=.5,
                original_span_fits=0.<=plan and spare>=17.5)
            # Only after estimation, check unwrapped change in the
            # registered position stream. This does not enter the plan.
            hist=table(p/'trace.csv.forces')
            begin=next(q for q in hist if q['index']=='223')
            n=sum(int(s['steps'])for s in hist if 0<=int(s['index'])<223)
            x=np.memmap(p/'trace.csv.poses','<f8',mode='r').reshape(-1,31)
            el=int(np.searchsorted(x[:,0],info['clock']-1.e-8))
            assert abs(x[el,0]-info['clock'])<1e-7
            result.update(post_grip_spin_deg=math.degrees(x[el,-1]-float(begin['spin0'])))
        out.append(result);print(tag,[(k,round(x,3)if type(x)==float else x)for k,x in result.items()if k in ['why','angle','sector_delta','observed_deg','post_grip_spin_deg','inward_deg','remaining_deg']])
    assert out[0]['observed_deg']==out[1]['observed_deg']
    record=dict(code=h(Path(__file__)),fit=h(m/'finish/腕机估角.py'),reference=h(root/'trace.csv.reset'),previous_open_angle=first,
     earlier_reset=base,held_W=31.,retrospective=True,scored=False,samples=out)
    (dest/'对槽/再握槽位.json').write_text(json.dumps(record,indent=1,allow_nan=False)+'\n')
if __name__=='__main__':assert __debug__;inspect(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve())
