"""Prescreen simultaneous positive normal torque on the two movable
digits using real four-bars, a common palm drive and unknown arrivals.
No best individual phase is usable as a wrist command."""
from pathlib import Path
import sys,os,csv,json,time
import numpy as np
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parent))
from 落点筛选 import Geometry,I,norm,sha,read
from 接触锥复核 import checked_solver
from 同起点 import table
def run(trial,branch,out):
    config=read(branch/'policy.json');assert config['target']==26.6
    j=config['at']+15
    first=sum(int(r['steps'])for r in table(branch/'trace.csv.forces')if int(r['index'])<j)
    assert first>0 and sha(trial/'input.json')==config['input']
    pose=np.fromfile(branch/'trace.csv.poses','<f8',count=31,offset=(first-1)*248)[1:]
    tool=Geometry(trial,pose);initial=tool.aim.copy()
    along=tool.orient@np.array([-np.sqrt(.75),.5,0.])
    solver=checked_solver();rows=[];start=time.time()
    for palm,offset in [(60.,0.),(67.5,0.),(67.5,.45),(67.5,-.45),(67.5,1.2),(67.5,-1.2)]:
        tool.aim=initial+along*offset;tool.arm(0.)
        for phase in np.arange(0,45,.5):
            a,status=tool.finger(palm,phase)
            x=dict(palm=palm,offset=offset,phase=phase,status=status);rows.append(x)
            if not a:continue
            # Projected normal torque gain is purely geometric before
            # optimization. A positive value does not prove positive load.
            beta=[]
            for i in range(3):
                sub=[float(N@v/max(1.e-8,norm(v)))for k,name,N,mu,Q,S,v,gap,z in a if k==i]
                beta.append(float(np.rad2deg(np.arcsin(np.clip(max(sub),-1.,1.)))))
            for k,t in enumerate(beta):x[f'best_normal_deg_F{3-k}']=t
            # Tangential moment only; include lateral balance and all three
            # actual transmission limits. No credit for axial support here.
            for cap in [15.,26.2]:
                sol=solver(a,tool.axis,cap,credit=0.,balance=True)
                key='op' if cap==15. else 'sim'
                if not sol:continue
                x[key+'_Nm']=sol['corrected_bound_Nm']
                x[key+'_axial_N']=sol['axial_N']
                x[key+'_palm_Nm']=sol['shared_spread_Nm']
                for g in sol['digits']:
                    x[key+'_normal_Nm_F'+str(g['finger'])]=g['radial_torque_Nm']
                    x[key+'_result_N_F'+str(g['finger'])]=g['resultant_N']
        print(trial.name,palm,offset,round(time.time()-start,2),flush=True)
    result=[]
    for palm,offset in sorted(set((q['palm'],q['offset'])for q in rows)):
        ok=[q for q in rows if q['palm']==palm and q['offset']==offset and 'sim_Nm'in q and 'op_Nm'in q]
        def stat(key):
            v=np.array([q[key]for q in ok])
            return [float(a) for a in np.quantile(v,[0.,.5,.90,1.])]if len(v)else None
        b=[min(q['sim_normal_Nm_F1'],q['sim_normal_Nm_F3'])for q in ok]
        result.append(dict(palm=palm,offset=offset,valid=len(ok),samples=90,op=stat('op_Nm'),sim=stat('sim_Nm'),
            smaller_normal_max=max(b)if b else None,both_positive=sum(y>1.e-6 for y in b)))
    out.mkdir(exist_ok=True,parents=True);label=trial.name
    path=out/(label+'.csv')
    with path.open('w')as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)),lineterminator='\n');w.writeheader();w.writerows(rows)
    report=dict(case=label,code=sha(Path(__file__)),grid=sha(path),source=sha(branch/'trace.csv.poses'),prior_step=first,profile=sha(branch/'policy.json'),
        geometry=sha(here.parent/'落点筛选.py'),solver=sha(here.parent/'接触锥复核.py'),results=result)
    (out/(label+'.json')).write_text(json.dumps(report,ensure_ascii=False,indent=1,allow_nan=False)+'\n')
if __name__=='__main__':
    assert __debug__
    run(*[Path(p).resolve()for p in sys.argv[1:4]])
