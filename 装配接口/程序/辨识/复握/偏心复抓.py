"""Falsifiable grasp search before any long, costly new control trial.
Use logged hand frames and a local arm IK. The phase coordinate rotates
the nut oppositely to the open wrist. It is a static alignment test only.
The output is a one-sided screen, never a contact bound for other poses.
"""
from pathlib import Path
import math,json,sys,csv
import numpy as np
from scipy.stats import qmc
from 承载位置 import read,sha,table
from 落点筛选 import Geometry
from 接触锥复核 import checked_solver
def evaluate(z,store,v):
    name,folder,bias,turn,axial={'C':('C_L01','片段',0.,133,0.),'TE':('TE_L09','复位/TE',None,223,-6.5)}[v]
    p=z/'新策略/终检版'/folder/name;trial=z/'记录'/name
    if bias is None:bias=float(table(p/'trace.csv.reset')[0]['inward_deg'])
    first=sum(int(r['steps'])for r in table(p/'trace.csv.forces')if 0<=int(r['index'])<turn)
    assert first>0
    q=np.fromfile(p/'trace.csv.poses',dtype='<f8',count=31,offset=(first-1)*248)[1:]
    g=Geometry(trial,q);initial=g.aim.copy();basis=g.orient[:,:2].copy()
    az=math.radians(-30)
    along=np.array([math.cos(az),math.sin(az)]);across=np.array([-along[1],along[0]])
    solver=checked_solver();rows=[];ranges=56. if v=='C'else 28.;travel=ranges-17.5
    def one(palm,angle,x,y,height,stage,base):
        off=basis@(along*x+across*y)
        g.aim=initial+off;g.arm(axial+height)
        f=dict(palm=palm,inward=angle,x=x,y=y,relative_height=height,stage=stage,candidate=base)
        rows.append(f)
        if angle<0 or angle>travel or palm<0 or palm>90:
            f['status']='outside corridor';return f
        data,status=g.finger(palm,bias-angle)
        f['status']=status
        if data:
            for cap in (30.,15.):
                sol=solver(data,g.axis,cap,credit=.004045319046628558,balance=True)
                if not sol:continue
                lab='sim'if cap==30 else 'manual'
                f[lab]=sol['corrected_bound_Nm']
                f[lab+'_pure']=sol['ring_Nm']
                f[lab+'_axial']=sol['axial_N']
                f[lab+'_weak']=min(a['resultant_N']for a in sol['digits'])
                f[lab+'_strong']=max(a['resultant_N']for a in sol['digits'])
                f[lab+'_spread']=sol['shared_spread_Nm']
        return f
    # 2 mm eccentricity, within the closure kinematics studied here. No
    # assumption that open approach, cables or sensor registration permit it.
    points=qmc.Sobol(4,scramble=True,seed=80347).random_base2(8)
    for i,x in enumerate(points):
        if i%64==0:print(v,'search',i,flush=True)
        one(35.+54.*x[0],travel*x[1],4.*x[2]-2.,4.*x[3]-2.,0.,'search',i)
    valid=[x for x in rows if x.get('sim',0.)>0]
    seeds=sorted(valid,key=lambda r:-r['sim'])[:5]
    def score(r):
        a=r['candidate']
        test=[r]
        # Retest even the best single-point geometries under small,
        # physically observable changes. Never drop an invalid closure.
        for j,scale in enumerate([.5,.3,.3,.4,.25]):
            for s in (-1,1):
                x=[r[k]for k in ['inward','x','y','relative_height','palm']]
                x[j]+=s*scale;test.append(one(x[4],*x[:4],'check',a))
        return dict(candidate=a,ok=sum('sim'in k for k in test),trials=len(test),
            min_sim_Nm=min(k.get('sim',0.)for k in test),median_sim_Nm=float(np.median([k.get('sim',0.)for k in test])),
            nominal_Nm=r['sim'],single_max15_Nm=max(k.get('manual',0.)for k in test))
    verify=[score(x)for x in seeds]
    out=store/'偏心';out.mkdir(exist_ok=True,parents=True);dst=out/(v+'.csv')
    with dst.open('w')as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),lineterminator='\n')
        w.writeheader();w.writerows(rows)
    proof=dict(case=name,count=256,valid=len(valid),span=ranges,remaining=travel,pilot=bias,target=26.6+axial,zero_lateral=True,
        reference=sha(p/'trace.csv.poses'),first=first,max15_Nm=max(q.get('manual',0.)for q in valid),
        summary=verify,script=sha(Path(__file__)),table=sha(dst),hypothesis_only=True)
    dst.with_suffix('.json').write_text(json.dumps(proof,ensure_ascii=False,indent=1)+'\n')
    print(v,len(valid),proof['max15_Nm'],verify,flush=True)
if __name__=='__main__':
    assert __debug__;evaluate(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
