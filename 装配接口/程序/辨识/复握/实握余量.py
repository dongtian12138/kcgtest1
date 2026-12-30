"""Pose-conditional static contact capacity evaluated on naturally loaded grips.
The simulator, arm, closure and shell pose are NOT repositioned. Query the
original collision detector with each recorded *pre-step* configuration.
Do not infer attainability from the cone solution or use it as a sensor.
"""
import csv,json,sys,math,inspect,textwrap
from pathlib import Path
here=Path(__file__).resolve().parent;sys.path[:0]=[str(here.parent),str(here.parent/'并行')]
import numpy as np,mujoco as mj
import 落点筛选 as law
from 接触锥复核 import checked_solver
from 轴力边界 import constrained
from 同起点 import sha,table,read
def contacts(g,q):
    m,d=g.m,g.d;d.qpos[:]=q
    mj.mj_fwdPosition(m,d)
    axis=d.xmat[26].reshape(3,3)[:,2].copy()
    assert max(abs(axis+d.xmat[25].reshape(3,3)[:,2]))<1.e-8
    rows=[]
    for c in d.contact:
        a,b=c.geom;u,v=m.geom_bodyid[c.geom]
        if u in g.labels and v==26:body,obj,sgn=u,b,1.
        elif v in g.labels and u==26:body,obj,sgn=v,a,-1.
        else:continue
        if c.dist>0:continue
        rows.append((g.labels[body],body,m.geom(obj).name,sgn,c))
    return rows,axis
def weights():
    # Run exactly the four-bar mechanical advantage code used in the
    # previous static screen, with no new solution of flexion coordinates.
    src=inspect.getsource(law.Geometry.finger)
    body=textwrap.dedent(src[src.index('        for i,body,name,sign,c in rows:'):src.index("        return out,'ok'")])
    src='def project(self,rows,axis):\n    out=[];d=self.d;m=self.m\n'+textwrap.indent(body,'    ')+'    return out\n'
    env=dict(vars(law));exec(compile(src,'<lever>','exec'),env);return env['project']
def run(z,dest,k):
    trial,f,j={'C5':('C_L01','握位/C_L01/shoulder5',133),'C21':('C_L01','握位/C_L01/shoulder21',133),
      'C':('C_L01','终检版/静置/C/C_L01',133),'TE':('TE_L09','终检版/后缘/TE/TE_L09',223),
      'TE2':('TE_L09','终检版/复位/TE/TE_L09',223)}[k]
    p=z/'新策略'/f;case=z/'记录'/trial
    assert sha(case/'start/live.mjb')==read(case/'manifest.json')['start/live.mjb']
    rec=table(p/'trace.csv.forces');turn,=[u for u in rec if int(u['index'])==j]
    n=sum(int(v['steps'])for v in rec if int(v['index'])<j)
    steps=int(turn['steps']);assert n>0
    def block(name,w,t='<f8',delay=0):
        return np.memmap(p/name,t,mode='r').reshape(-1,w)[n-delay:n+steps-delay]
    q=block('trace.csv.poses',31,delay=1)
    m=block('2.f64',22);split=block('digits.f32.split',24,'<f4').astype(float).reshape(-1,3,8)
    force=block('digits.f32',24,'<f4').astype(float)[:,15:].reshape(-1,3,3)
    assert np.max(abs(q[:,0]+m[:,1]-m[:,0]))<1.e-7 and np.max(abs(q[1:,-1]-m[:-1,3]))<1.e-10
    assert np.max(abs(m[:,[8,14,20]]*.001+split[:,:,2]+split[:,:,3]))<1.e-6
    assert np.all(m[:,[21,15,9]]==0.)and np.all(m[:,[16,10,4]]==m[:,[17,11,5]])
    assert np.max(abs(np.linalg.norm(force,axis=2)-m[:,[7,13,19]]))<1.e-5
    tau=m[:,[8,14,20]].sum(1)*.001
    c=np.cumsum(np.r_[0.,tau]);win=int(np.argmax(c[768:]-c[:-768]))
    ids=sorted(set(range(32,steps,128))|set(range(win,win+768,32)))
    g=law.Geometry(case,q[0,1:].copy());project=weights();free=checked_solver();limited=constrained()
    h=.004045319046628558
    tests=[('fixed_30',limited,30.,0.,True),('balanced_30',free,30.,h,True),
           ('balanced_15',free,15.,h,True),('relaxed_30',free,30.,h,False)]
    rows=[]
    for a in ids:
        points,axis=contacts(g,q[a,1:]);contact=project(g,points,axis)
        mask=[sum(c[0]==i for c in contact)for i in range(3)]
        axial=float(axis@force[a].sum(axis=0))
        assert abs(axial+split[a,:,:2].sum())<1.e-4
        r=dict(step=n+a,rel=a,peak_window=int(win<=a<win+768),angular_deg=np.rad2deg(q[a,-1]-q[0,-1]),measured_Nm=tau[a],
             normal_Nm=-split[a,:,2].sum(),friction_Nm=-split[a,:,3].sum(),load_N=max(m[a,[7,13,19]]),
             axial_N=axial,lateral_N=np.linalg.norm(force[a].sum(axis=0)-axis*axial),
             contacts=sum(mask),support=split[a,:,7].sum(),missing_pairs=int(sum(i<j for i,j in zip(mask,split[a,:,7]))))
        rows.append(r)
        if not any(mask)or r['missing_pairs']:continue
        for i in range(3):
            angles=[math.degrees(math.asin(np.clip(N@t/np.linalg.norm(t),-1.,1.)))for u,name,N,mu,Q,S,t,gap,z1 in contact if u==i]
            r['best_normal_F'+str(3-i)]=max(angles)if angles else None
            r['torque_F'+str(3-i)]=-split[a,i,2:4].sum()
        for label,solver,limit,credit,bal in tests:
            u=solver(contact,axis,limit,credit=credit,balance=bal)
            if not u:continue
            r[label]=u['corrected_bound_Nm']
            r[label+'_axial']=u['axial_N']
            r[label+'_lateral']=math.sqrt(max(0.,u['net_N']**2-u['axial_N']**2))
            r[label+'_residual']=u['dual_correction_Nm']
    out=dest/'实握载荷';out.mkdir(exist_ok=True,parents=True);path=out/(k+'.csv')
    with path.open('w')as b:
        w=csv.DictWriter(b,fieldnames=list(dict.fromkeys(y for v in rows for y in v)),lineterminator='\n')
        w.writeheader();w.writerows(rows)
    def stat(a,field):
        u=np.array([s[field]for s in a if s.get(field)!=None])
        return dict(n=len(u),q=np.quantile(u,[0.,.1,.50,.9,1.]).tolist())if len(u)else dict(n=0,q=None)
    fields=['measured_Nm','normal_Nm','friction_Nm','load_N','axial_N','lateral_N','fixed_30','balanced_30','balanced_15','relaxed_30','relaxed_30_lateral']
    side=[r for r in rows if r['peak_window']and (r['rel']-win)%32==0]
    assert len(side)==24
    data=dict(case=trial,label=k,stage=j,score=False,realizable=False,code=sha(Path(__file__)),table=sha(path),
              source={x:sha(p/x)for x in ('trace.csv.poses','digits.f32','digits.f32.split','trace.csv.forces','2.f64')},
              methods={f.name:sha(f)for f in [here/'轴力边界.py',here.parent/'落点筛选.py',here.parent/'接触锥复核.py']},
              asset=sha(case/'start/live.mjb'),count=len(rows),missing=sum(r['missing_pairs']for r in rows),first=n,
              window_start=win,peak_Nm=tau[win:win+768].mean(),timed={s:stat([r for r in rows if r['rel']%128==32],s)for s in fields},
              selected={s:stat(side,s)for s in fields})
    path.with_suffix('.json').write_text(json.dumps(data,indent=1,ensure_ascii=False,allow_nan=False)+'\n')
    print(k,len(rows),data['missing'],round(data['peak_Nm'],4),*[round(data['selected'][s]['q'][2],4)if data['selected'][s]['n']else None for s in fields[6:]],flush=True)
if __name__=='__main__':
    assert __debug__
    for k in sys.argv[3:]:run(Path(sys.argv[1]),Path(sys.argv[2]),k)
