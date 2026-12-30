"""At fixed measured axes and depth, scan only the angular registration of
the internal thread over one symmetry sector. This is a collision gauge;
no physical trajectory is generated and the assembly score is untouched."""
from pathlib import Path
import argparse,sys,json,os,tempfile,importlib
import numpy as np, fcl
from scipy.spatial.transform import Rotation
from 整程 import read,sha,base
sys.path[:0]=[str(base),str(base/'程序')]
from 壳体柔度.witness import objects
from 接口几何 import Model
def query(b,rec,output,step=.125):
    assert step in (1.,.5,.25,.125)
    meta=read(b/'model_provenance.json');name=rec['name'];z=Model.from_build(meta)
    assert rec['model']==sha(b/'model_provenance.json')and rec['controller']=='L'
    sys.path.insert(0,str(z.model))
    g=importlib.import_module(('te38999'if z.te else 'j599')+'.gauge')
    assert sha(Path(g.__file__))==rec['gauge']
    ref=g.Clearance();assert abs(ref.backlash-.1906410588864)<1e-9
    angles=np.arange(-60.,60.,step);rads=np.deg2rad(angles)
    q=Rotation.from_rotvec(np.c_[rads*0,rads*0,rads]).as_matrix()
    data=[];tags=['as_run','zero_xy','vertical','coaxial']
    for v in rec['points']:
        item=dict(action=v['action'],step=v['step'],N=v['N'],sleeve_depth_mm=v['analytic']['sleeve_depth_mm'],
           phase_deg=v['phase_deg'],tilt_deg=v['tilt_deg'],lateral_mm=v['lateral_mm'],registration=[])
        data.append(item)
    with tempfile.TemporaryDirectory()as raw:
        for fine in (.50,.25):
            f=Path(raw)/'mesh';stamp=z.thread(f,fine);assert stamp in rec['meshes']
            bodies=objects(f)
            def check(R,t):
                tx=fcl.Transform(np.ascontiguousarray(R.T),-R.T@t)
                for i,a in enumerate(bodies[0]):
                    a.setTransform(tx)
                    for j,b in enumerate(bodies[1]):
                        if fcl.collide(a,b,fcl.CollisionRequest(),fcl.CollisionResult()):return True
                return False
            for i,v in enumerate(rec['points']):
                R=np.array(v['sleeve_R']);t=np.array(v['sleeve_origin_mm'])
                flip=np.diag([-1.,1.,-1.]);quat=Rotation.from_matrix(R@flip).as_quat()
                yaw=2*np.arctan2(quat[2],quat[3])
                assert abs((-np.degrees(yaw))%120-v['phase_deg'])<1e-8
                level=Rotation.from_rotvec([0,0,yaw]).as_matrix()@flip
                center=np.array([0.,0.,t[2]])
                assert abs(-t[2]-z.half-data[i]['sleeve_depth_mm'])<1.e-9
                refclear=np.array([not any(lo<=-t[2]-z.half<=hi for lo,hi in ref.intervals(a-yaw)) for a in rads])
                for label,r,p in zip(tags,[R,R,level,level],[t,center,t,center]):
                    ok=np.array([not check(B,p)for B in r@q])
                    nominal=bool(ok[len(ok)//2]);idx=0 if fine==.5 else 1
                    assert nominal== (len(v['tests'][label][idx]['pairs'])==0)
                    slots=angles[ok]
                    diff=angles[ok!=refclear].tolist()if label=='coaxial'else None
                    transitions=[]
                    for edge in np.flatnonzero(np.roll(ok,-1)!=ok):
                        lo=angles[edge];hi=lo+step
                        for _ in range(11):
                            probe=.5*(hi+lo)
                            inc=Rotation.from_rotvec([0.,0.,np.deg2rad(probe)]).as_matrix()
                            free=not check(r@inc,p)
                            if free==ok[edge]:lo=probe
                            else:hi=probe
                        transitions.append(dict(angle_deg=.5*(hi+lo),opening=bool(not ok[edge])))
                    assert len(transitions)%2==0
                    width=None
                    if transitions:
                        width=sum((-1. if x['opening']else 1.)*x['angle_deg'] for x in transitions)
                        if transitions[0]['opening']==False:width+=120.
                        assert abs(width-step*ok.sum())<len(transitions)*step
                    node=dict(type=label,tessellation_deg=fine,nominal_open=nominal,sampled_open=int(ok.sum()),
                         transition_width_deg=width,transitions=transitions,
                         sampled_width_deg=float(step*ok.sum()),nearest_sample_deg=float(slots[np.argmin(abs(slots))])if len(slots)else None,
                         angular_offsets_deg=slots.tolist(),coaxial_differences=diff)
                    data[i]['registration'].append(node)
    for item in data:
        a=item['registration'];out=[]
        for j,k in enumerate(tags):
            left,right=a[j],a[j+4]
            assert left['type']==right['type']==k
            out.append([k,left['sampled_width_deg'],right['sampled_width_deg'],right['nearest_sample_deg']])
        print(name,item['action'],out,flush=True)
    note=dict(name=name,model=rec['model'],input=rec['input'],partial=rec['partial'],run_id=rec['run_id'],points=data,
             motor_command=False,sampled_width_is_not_probability=True,step_deg=step,interval_deg=[-60.,60.],
             program=sha(Path(__file__)),parent=rec['script'],method='All three starts at a frozen transform. Internal thread clock only. No constraint solution and no actuation.')
    output.mkdir(parents=True,exist_ok=True);dest=output/(name+'.json')
    tmp=dest.with_suffix('.partial');tmp.write_text(json.dumps(note,ensure_ascii=False,indent=1,allow_nan=False)+'\n')
    tmp.replace(dest)
if __name__=='__main__':
    if not __debug__:raise SystemExit('checks require assertions')
    p=argparse.ArgumentParser(description=__doc__)
    for s in ('model','origin','dest'):p.add_argument(s,type=Path)
    p.add_argument('--step',type=float,default=.125)
    a=p.parse_args();query(a.model.resolve(),read(a.origin),a.dest.resolve(),a.step)
