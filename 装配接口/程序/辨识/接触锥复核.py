"""Post-check selected poses from the independent screening. Force in N,
torque in Nm. Refine the numerical dual with the contribution of its
residual. Conditional static bound, no reachable-grip or physical safety claim.
"""
import json,csv,sys,os,argparse,math,inspect
from pathlib import Path
import numpy as np
import 落点筛选 as s
from 整程 import read,sha
def certify(rows,axis,limit,credit,balance,solution,B,b,obj,F,D):
    # The solver uses Bx + slack = b, minimize -obj*x. Project the dual
    # into the product of self-dual second-order cones. The zero-cone
    # multipliers for horizontal balance are free.
    m=len(rows);x=np.array(solution.x);z=np.array(solution.z)
    pos=0
    for a in [3]*m+[4]*3:
        z[pos]=max(z[pos],np.linalg.norm(z[pos+1:pos+a])+1.e-12)
        pos+=a
    z[pos:pos+8]=np.maximum(0,z[pos:pos+8])
    assert pos+8+(2 if balance else 0)==len(z)
    residual=(obj-B.T@z).reshape(-1,3)
    adj=0.;margin=1.e10;components=[]
    for i in range(3):
        group=[j for j,r in enumerate(rows) if r[0]==i]
        if not group:continue
        n=sum(rows[j][2]for j in group);n=n/np.linalg.norm(n)
        ratio=0.;torsion=np.zeros(2)
        for j in group:
            _,_,N,mu,Q,S,T,gap,h=rows[j];e=residual[j];v=x[j*3:j*3+3]
            assert abs(np.linalg.norm(N)-1.)<1.e-10
            a=float(n@N-mu*np.linalg.norm(n-(n@N)*N))
            if a<=1.e-9:return None
            margin=min(margin,a)
            gain=float(e@N+mu*np.linalg.norm(e-(e@N)*N))
            ratio=max(ratio,(gain+1.e-12)/(a-1.e-12))
            rn=(v@N)*N;torsion+=np.array([T@rn,T@(v-rn)])
        adj+=ratio*limit
        components.append(dict(finger=3-i,radial_torque_Nm=float(torsion[0]),tangent_torque_Nm=float(torsion[1]),
                            resultant_N=float(np.linalg.norm(F[i]@x)),actuator_Nm=float(D[i]@x)))
    total=(F@x).sum(0);helper=credit*float(total@axis)
    bound=float(b@z+adj+1.e-9);lower=float(obj@x)
    if bound+1.e-6<lower:raise AssertionError('dual direction')
    return dict(corrected_bound_Nm=bound,solver_Nm=lower,dual_correction_Nm=adj,dual_residual_m=float(np.linalg.norm(residual)),
       min_cone_projection=margin,net_N=float(np.linalg.norm(total)),axial_N=float(total@axis),axial_credit_Nm=helper,
       ring_Nm=lower-helper,shared_spread_Nm=float(D[3]@x),digits=sorted(components,key=lambda d:d['finger']))
def checked_solver():
    t=inspect.getsource(s.bound)
    last='return -float(s.obj_val_dual)'
    assert t.count(last)==1
    t=t.replace(last,'return certify(rows,axis,limit,credit,balance,s,B,b,obj,F,D)')
    env={**vars(s),'certify':certify}
    exec(compile(t,'<dual-check>','exec'),env)
    return env['bound']
def qualify(trial,root,out):
    name=trial.name;meta=read(root/(name+'.json'));csvfile=root/(name+'.csv')
    assert sha(trial/'start/live.mjb')==meta['source'] and sha(Path(s.__file__))==meta['code']
    with csvfile.open()as f:rows=list(csv.DictReader(f))
    assert len(rows)==1470 and len({(r['down_mm'],r['palm_deg'],r['initial_phase_deg'])for r in rows})==1470
    g=s.Geometry(trial,np.array(meta['state']));solver=checked_solver()
    heights=sorted({float(r['down_mm'])for r in rows});groups=[];cases=[]
    for h in heights:
        band=[a for a in rows if float(a['down_mm'])==h]
        valid=[a for a in band if all(a[f]for f in ['max15','max26','max30','balanced26'])]
        info=dict(height=h,count=len(band),reasons={k:sum(a['result']==k for a in band) for k in set(a['result']for a in band)},solved=len(valid))
        groups.append(info)
        if not valid:continue
        for k in ['max15','max26','max30','balanced26']:
            v=np.array([float(x[k])for x in valid])
            info[k]=dict(low=float(v.min()),median=float(np.median(v)),p90=float(np.quantile(v,.9)),max=float(v.max()))
        chosen={}
        for k in ['max15','max26','max30','balanced26']:
            best=max(valid,key=lambda x:float(x[k]))
            key=(float(best['palm_deg']),float(best['initial_phase_deg']))
            chosen.setdefault(key,[]).append(k)
        for (palm,phase),criteria in chosen.items():
            for flex,depth in [(True,.012),(True,.003),(True,.025),(False,.012)]:
                g.arm(h)
                if not flex:g.d.qpos[s.I-1]=0.
                b,why=g.finger(palm,phase,depth)
                case=dict(height=h,palm=palm,phase=phase,criteria=criteria,retain_flex=flex,depth=depth,status=why)
                cases.append(case)
                if not b:continue
                case['members']=[dict(f=3-r[0],part=r[1],depth_mm=-r[-2],axial_mm=-r[-1]-.5) for r in b]
                # Test sampled monotone approach to the selected terminal
                # aperture. Bisection overshoots are not physical motions.
                goal=g.d.qpos[s.I].copy();lo=g.src[s.I]-.055
                extra=set();touch=[0,0,0]
                for u in np.linspace(0.,1.,21):
                    gaps,_,e=g.close(lo+(goal-lo)*u)
                    extra.update(e)
                    for i in range(3):touch[i]+=int(gaps[i]<0.)
                case['approach_extra']=[list(k)for k in sorted(extra)];case['approach_touch_samples']=touch[::-1]
                for k,c,balance in [('max15',15.,False),('max26',26.2,False),('max30',30.,False),('balanced26',26.2,True)]:
                    v=solver(b,g.axis,c,balance=balance)
                    case[k]=v
                    if flex and depth==.012 and k in criteria and v:
                        assert abs(info[k]['max']-v['solver_Nm'])<2.e-5
        print(name,h,info.get('solved'),info.get('balanced26',{}).get('max'),flush=True)
    content=dict(case=name,source=sha(csvfile),geometry=meta,script=sha(Path(__file__)),groups=groups,checks=cases)
    out.mkdir(exist_ok=True,parents=True);(out/(name+'.json')).write_text(json.dumps(content,indent=1,allow_nan=False,ensure_ascii=False)+'\n')
    (out/(name+'.csv')).write_bytes(csvfile.read_bytes())
if __name__=='__main__':
    assert __debug__;qualify(*map(Path,sys.argv[1:4]))
