"""Recheck the actual encoder command, time, line of sight, exposure and
release decision. The camera scoring code is the original unmodified
one. A numerical kinematic screen is never substituted for the two frames.
"""
from 图像独立回读 import *
import mujoco as mj, inspect
from 接触扇区 import get
from 分支复查 import audit as branch_check
from 终检视角 import estimate
from 视觉落指 import ids
def named():
    return [('settled_share','paired_window',208,213),('confirmed_seal','paired_view',223,228)]
def audit(parent,variant,j,last):
    v='P60';t='C_L09'
    p,_,o=paths(v,t);model=cmodel(v)
    CENTER,fit_rim,_,_=load(v);sys.path.insert(0,str(model/'finish'))
    import 光学接口 as legacy
    from 视觉止口 import assess
    from 双侧余隙 import test
    from 后环测高 import measure
    from twin import proof
    old=D/v/'同抓/phase_grid'/parent/f'{t}_208_{last}'/'记录'
    new=D/v/'同抓'/('phase_grid+'+parent)/variant/f'{t}_{j+1}_{last}'/'记录'
    report=O/new.parent.relative_to(D).with_suffix('.json')
    if not report.is_file():return
    meta=read(new.parent/'登记.json');summary=read(report)
    assert meta==summary['entry'] and meta['scored']==False and not summary['scored']
    assert meta['signals'][f'finish/trajectory.csv.at_{j+1}']==sha(old/f'trace.csv.rest_{j+1}')
    assert meta['signals'][f'finish/trajectory.csv.at_{j+1}.ctrl']==sha(old/f'trace.csv.rest_{j+1}.ctrl')
    assert meta['program']['optics']==ids(model,variant)
    cfg=read(p/'finish/request.json');centre=cfg['corridor']['parameters'][1]
    source=read(model/'finish/protocol.json')
    def logs(d,tag):return lines(d/('trace.csv.'+tag))
    def one(d,tag):
        rows=[x for x in map(json.loads,(d/'camera'/(tag+'.jsonl')).read_text().splitlines())
                  if x.get('action',x.get('read'))==last]
        x,=rows;return x
    empty=img(p/'pickup/depth.npz','fixture')
    before=one(old,'view_plan');after=one(new,'view_plan')
    for k in ('action','clock','encoded','change_rad','stay','mid'):assert before[k]==after[k],k
    assert before['selection']==1
    motion=next(z for z in logs(new,'forces')if int(z['index'])==last)
    assert int(motion['act'])==3 and abs(after['clock']-float(motion['t0'])-cfg['actions'][last][1]+.25)<1e-6
    x=get(v,new/'trace.csv.poses',31);ix=np.argmin(abs(x[:,0]-after['clock']))
    assert abs(x[ix,0]-after['clock'])<1.e-7 and np.array_equal(proof.encode(x[ix,1:22]),after['encoded'])
    shift=after['change_rad'];q=np.array(after['encoded'])
    # Both relative predictions use the original robot shadow function.
    original=one(old,'optics');now=one(new,'optics')
    plan=legacy.planner(empty,now['profile'])
    _,here,mid=plan(q,shift);_,here2,mirror=plan(q,2*shift)
    assert list(here)==list(here2)==after['stay'] and list(mid)==after['mid']and list(mirror)==after['opposite']
    assert here[0]<8 and mid>here and mirror>mid and after['selection']==2
    packets=get(v,new/'trace.csv.sensing',14);s=packets[packets[:,1]==last]
    assert abs(s[0,10]-math.degrees(centre+shift))<1.e-7
    assert abs(s[-1,10]-math.degrees(centre-shift))<1.e-7
    assert 2*abs(math.degrees(shift))<=cfg['actions'][j][2]
    arm=mj.MjModel.from_binary_path(str(p/'start/arm.mjb'));bounds=arm.numeric('soft_rad').data[12:14]
    assert bounds[0]+math.radians(4)<=q[6]+2*shift<=bounds[1]-math.radians(4)
    newb=get(v,new/'2.f64',22)
    oldb=get(v,old/'2.f64',22);begin=meta['at']
    n=int(np.searchsorted(newb[:,0],float(motion['t0'])+cfg['actions'][last][1]+1e-7))
    assert n>0 and np.array_equal(newb[:n],oldb[begin:begin+n])
    mask=(newb[:,0]>float(motion['t0'])+1.e-7)&(newb[:,0]<=float(motion['t1'])+1.e-7)
    assert mask.sum()==int(motion['steps']) and not newb[mask][:,[4,10,16,9,15,21]].any()
    ready=next(a for a in logs(old,'qualification') if int(a['turn'])==j)
    seen=next(a for a in logs(new,'qualification') if int(a['turn'])==j)
    assert ready==seen and int(ready['current'])and int(ready['challenge_n'])==600
    # Gap screening uses the same measurements, no back-face approximation.
    def score(d,r):
        fn=d/'camera'/('exposure_'+str(last)+'.npz')
        pictures={name:img(fn,name) for name in ('wrist','fixed')}
        params,=[u['camera']for u in source['inputs'].values()if u['tag']==r['mode']]
        evidence=assess(empty,pictures,CENTER,fit_rim,r['profile'],params)
        assert evidence==r['evidence'] and test(evidence,params[1])[-1]==r['compatible']
        counts={}
        for camera,photo in pictures.items():
            diag={};measure(empty,photo,CENTER,r['profile'][0],fit_rim,diag)
            counts[camera]=diag.get('inlier_counts',[])
        return dict(exposure=sha(fn),compatible=r['compatible'],inliers=counts,
            sectors={a:int((np.array(b)>=4).sum()) for a,b in counts.items()},capture_and_estimation_s=r['cost_s'],
            estimator_s=r.get('processing_s'),readings=evidence['readings'])
    left,right=score(old,original),score(new,now)
    assert not left['compatible']
    assert right['compatible']==summary['open']
    branch=branch_check(v,new,newb,summary)
    record=dict(**branch,source=sha(Path(__file__)),fixed_model=sha(model/'finish/视觉止口.py'),quorum=sha(model/'finish/双侧余隙.py'),
        receipt=sha(report),scored=False,act=last,same_physics_steps=n,no_contact_steps=int(mask.sum()),matched_before_camera=ready,
        prior=left,current=right,plan=after,initial_command_deg=s[0,10],centre_deg=math.degrees(centre),target_deg=s[-1,10],
        encoder_deg=s[-1,5],arm_range_rad=bounds.tolist(),arm_target_rad=float(q[6]+2*shift),held3=summary['held3'],
        timing=dict(planning_available_s=.25,analysis_available_s=float(motion['t1'])-now['clock']))
    write(O/v/'张手观测'/f'{variant}.json',record)
    print(variant,n,left['sectors'],right['sectors'],right['compatible'],summary['held3'],branch['fixture_steps'],branch['unobstructed'])
if __name__=='__main__':
    assert __debug__
    for entry in named():audit(*entry)
