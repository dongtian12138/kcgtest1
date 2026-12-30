"""Conditional extension from the TE 28 degree setting toward the
nominal +/-28 degree sector, preserving the planned 17.5 degree arc.
No physical clearance or eligibility is inferred from that nominal sector.
This study does not issue commands or rotate the actual nut.
"""
from pathlib import Path
import sys,math,json,csv,hashlib
from scipy.spatial.transform import Rotation
import numpy as np
here=Path(__file__).resolve().parent
sys.path[:0]=[str(here.parent),str(here.parent/'并行')]
from 落点筛选 import Geometry
from 轴力边界 import constrained
from 接触锥复核 import checked_solver
from 同起点 import sha,table,read
def screen(z,dest):
    p=z/'新策略/终检版/后缘/TE/TE_L09';trial=z/'记录/TE_L09';phase=223
    item,=table(p/'trace.csv.reset')
    shift=float(item['inward_deg']);span=float(item['span_deg']);reserve=17.5
    n=sum(int(t['steps'])for t in table(p/'trace.csv.forces')if int(t['index'])<phase)
    q=np.fromfile(p/'trace.csv.poses','<f8',count=31,offset=248*(n-1))[1:]
    g=Geometry(trial,q);axis=g.axis.copy()
    center=g.d.xpos[26].copy();hand=g.aim.copy();rot=g.orient.copy()
    capped=constrained();free=checked_solver()
    out=[]
    def test(palm,move,indent=.012,axial=0.,bias=0.):
        # Reorient the HAND, not the engaged ring. The gripper roll
        # convention in the planner is opposite the nut's local axis.
        r=Rotation.from_rotvec(axis*math.radians(move-shift)).as_matrix()
        joint_before=g.src[29]
        g.aim=center+r@(hand-center);g.orient=r@rot
        g.aim+=g.orient[:,:2]@np.array([math.cos(math.pi/6),-.5])*bias
        rec=dict(palm_deg=palm,reset_deg=move,nominal_compression_mm=indent,axial= axial,offset=bias)
        out.append(rec)
        try:
            g.arm(axial)
            points,code=g.finger(palm,0.,penetration=indent)
        except (ValueError,AssertionError,np.linalg.LinAlgError):
            rec['status']='unresolved';return
        assert g.d.qpos[29]==joint_before and np.max(abs(g.d.qpos[21:]-q[21:]))<1.e-10
        lo,hi=g.m.jnt_range[6]
        q7=math.degrees(g.d.qpos[6])
        rec.update(arm7_deg=q7,terminal_q7_estimate=q7+reserve,low_margin=q7-math.degrees(lo),high_margin=math.degrees(hi)-q7-reserve)
        rec['status']=code
        if not points:return
        for k in range(3):
            a=[math.degrees(math.asin(np.clip(t@N/np.linalg.norm(t),-1.,1.)))for j,b,N,mu,Q,S,t,gap,zz in points if j==k]
            rec['best_F'+str(3-k)]=max(a)
        for key,solver,balance in [('ball',capped,True),('side',capped,False),('nominal',free,True),('relaxed',free,False)]:
            s=solver(points,axis,30.,credit=.004045319046628558,balance=balance)
            if not s:continue
            rec[key]=s['corrected_bound_Nm'];rec[key+'_direct']=s['ring_Nm'];rec[key+'_spread']=s['shared_spread_Nm']
            rec[key+'_sideN']=math.sqrt(max(0.,s['net_N']**2-s['axial_N']**2))
            rec[key+'_axialN']=s['axial_N'];rec[key+'_residual']=s['dual_correction_Nm']
    assert span==28. and reserve==17.5
    # Study wrist limits independently of the commanded schedule.
    # Exclude the 0 ... 10.5 degree portion already examined.
    for palm in (60.,45.,75.,89.):
        for move in np.r_[np.arange(-14.,-.1,.5),np.arange(11.,24.6,.5)]:
            test(palm,float(move))
        print(palm,len(out),flush=True)
    main=len(out)
    assert main==224
    record=max((r for r in out if 'ball'in r),key=lambda i:i['ball'])
    for z0 in [-.35,0.,.35]:
        for dp in [-2.,-1.,0.,1.,2.]:
            u=record['reset_deg']+dp
            if -14.<=u<=24.5:test(record['palm_deg'],u,axial=z0)
    summary={}
    for key in ['ball','side','nominal','relaxed']:
        group=[r for r in out[:main]if key in r]
        best=max(group,key=lambda r:r[key])
        summary[key]=dict(ok=len(group),best=best[key],direct=best[key+'_direct'],palm=best['palm_deg'],angle=best['reset_deg'],
            lateral=best[key+'_sideN'],assist=best[key+'_axialN'],median=float(np.median([t[key]for t in group])))
        print(key,summary[key])
    folder=dest/'实握载荷/扩展转腕';folder.mkdir(exist_ok=True,parents=True);path=folder/'TE_L09.csv'
    with path.open('w')as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in out for k in r)),lineterminator='\n');w.writeheader();w.writerows(out)
    doc=dict(scored=False,actuated=False,signal_for_control=False,station=phase,first_step=n,selected=shift,
        summary=summary,main=main,region=[-14.,24.5],dynamic_collision_checked=False,expanded=len(out),source=sha(p/'trace.csv.poses'),code=sha(Path(__file__)),grid=sha(path),
        reset=sha(p/'trace.csv.reset'),asset=sha(trial/'start/live.mjb'))
    path.with_suffix('.json').write_text(json.dumps(doc,indent=1,allow_nan=False)+'\n')
if __name__=='__main__':
    assert __debug__;screen(Path(sys.argv[1]),Path(sys.argv[2]))
